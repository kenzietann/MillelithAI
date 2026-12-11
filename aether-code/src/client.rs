//! Talks to the Aether proxy (scripts/serve_gguf.py) over plain HTTP.
//!
//! The proxy tokenizes the text with the model's own tokenizer and asks llama-server for the
//! continuation, so this client only sends and receives text.

use serde_json::{Value, json};
use std::time::Duration;

#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub prompt: String,
    pub max_tokens: u32,
    pub temperature: f64,
    pub stop: Vec<String>,
    /// code after the cursor: the model then fills the gap between `prompt` and this
    pub suffix: Option<String>,
    /// the file name the model is told it is editing; None lets the proxy guess from the code
    pub path: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Completion {
    pub text: String,
    pub finish_reason: String,
    pub tokens: u64,
}

#[derive(Clone)]
pub struct Client {
    base: String,
    agent: ureq::Agent,
}

impl Client {
    pub fn new(base: &str) -> Self {
        let mut config = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(180)))
            .http_status_as_error(false);
        // ureq reads HTTP_PROXY but not NO_PROXY: without this a school or office proxy would be asked
        // to reach 127.0.0.1 (and answer 403).
        let no_proxy = std::env::var("NO_PROXY").or_else(|_| std::env::var("no_proxy")).unwrap_or_default();
        if proxy_bypassed(&host_of(base), &no_proxy) {
            config = config.proxy(None);
        }
        let agent: ureq::Agent = config.build().into();
        Self { base: base.trim_end_matches('/').to_string(), agent }
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    pub fn healthy(&self) -> bool {
        match self.agent.get(&format!("{}/health", self.base)).call() {
            Ok(response) => response.status().is_success(),
            Err(_) => false,
        }
    }

    pub fn complete(&self, request: &Request) -> Result<Completion, String> {
        let mut body = json!({
            "model": "aether-code",
            "prompt": request.prompt,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "stop": request.stop,
        });
        if let Some(suffix) = request.suffix.as_ref().filter(|s| !s.is_empty()) {
            body["suffix"] = json!(suffix);
        }
        if let Some(path) = &request.path {
            body["path"] = json!(path);
        }
        let mut response = self
            .agent
            .post(&format!("{}/v1/completions", self.base))
            .header("content-type", "application/json")
            .send(body.to_string())
            .map_err(|error| format!("cannot reach the server at {}: {error}", self.base))?;
        let status = response.status();
        let text = response
            .body_mut()
            .read_to_string()
            .map_err(|error| format!("bad answer from the server: {error}"))?;
        if !status.is_success() {
            let shown: String = text.chars().take(200).collect();
            return Err(format!("the server answered {status}: {shown}"));
        }
        parse_completion(&text)
    }
}

/// "http://127.0.0.1:8089/x" -> "127.0.0.1", "http://[::1]:80" -> "::1"
fn host_of(base: &str) -> String {
    let rest = base.split("://").last().unwrap_or(base);
    let authority = rest.split('/').next().unwrap_or(rest);
    let authority = authority.rsplit('@').next().unwrap_or(authority);
    if let Some(inner) = authority.strip_prefix('[') {
        return inner.split(']').next().unwrap_or(inner).to_string();
    }
    authority.split(':').next().unwrap_or(authority).to_lowercase()
}

/// This machine is never reached through a proxy; other hosts follow the NO_PROXY list
/// (`*`, names, or `.domain` suffixes).
fn proxy_bypassed(host: &str, no_proxy: &str) -> bool {
    if matches!(host, "localhost" | "127.0.0.1" | "::1") {
        return true;
    }
    no_proxy.split(',').map(|entry| entry.trim().to_lowercase()).filter(|entry| !entry.is_empty()).any(|entry| {
        let suffix = entry.trim_start_matches('.');
        entry == "*" || host == suffix || host.ends_with(&format!(".{suffix}"))
    })
}

pub fn parse_completion(text: &str) -> Result<Completion, String> {
    let value: Value = serde_json::from_str(text).map_err(|error| format!("the answer is not JSON: {error}"))?;
    let choice = value["choices"].get(0).ok_or("the answer has no choices")?;
    Ok(Completion {
        text: choice["text"].as_str().ok_or("the answer has no text")?.to_string(),
        finish_reason: choice["finish_reason"].as_str().unwrap_or("").to_string(),
        tokens: value["usage"]["completion_tokens"].as_u64().unwrap_or(0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::thread;

    #[test]
    fn this_machine_never_goes_through_a_proxy() {
        assert_eq!(host_of("http://127.0.0.1:8089"), "127.0.0.1");
        assert_eq!(host_of("http://[::1]:8089/v1"), "::1");
        assert_eq!(host_of("https://user@Example.com:9/x"), "example.com");
        for local in ["http://127.0.0.1:8089", "http://localhost:1", "http://[::1]:2"] {
            assert!(proxy_bypassed(&host_of(local), ""), "{local}");
        }
        assert!(!proxy_bypassed("example.com", ""));
        assert!(proxy_bypassed("nas.local", "localhost,.local"));
        assert!(proxy_bypassed("example.com", "*"));
        assert!(proxy_bypassed("api.example.com", "example.com"));
        assert!(!proxy_bypassed("notexample.com", "example.com"));
    }

    #[test]
    fn parses_the_proxys_answer() {
        let answer = r#"{"id":"cmpl-1","choices":[{"text":"hi","finish_reason":"stop","index":0}],"usage":{"completion_tokens":2}}"#;
        let completion = parse_completion(answer).unwrap();
        assert_eq!(completion, Completion { text: "hi".into(), finish_reason: "stop".into(), tokens: 2 });
        assert!(parse_completion("nope").is_err());
        assert!(parse_completion(r#"{"choices":[]}"#).is_err());
    }

    /// a one-request fake server: returns what it was sent, answers with `reply`
    fn fake_server(status: &str, reply: &'static str) -> (String, mpsc::Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (tx, rx) = mpsc::channel();
        let status = status.to_string();
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut data = Vec::new();
            let mut buffer = [0u8; 4096];
            loop {
                let count = stream.read(&mut buffer).unwrap();
                data.extend_from_slice(&buffer[..count]);
                let text = String::from_utf8_lossy(&data).to_string();
                if let Some(split) = text.find("\r\n\r\n") {
                    let length = text[..split]
                        .lines()
                        .find_map(|line| line.to_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap()))
                        .unwrap_or(0);
                    if data.len() >= split + 4 + length {
                        tx.send(text[split + 4..].to_string()).unwrap();
                        break;
                    }
                }
                if count == 0 {
                    break;
                }
            }
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                reply.len()
            );
            stream.write_all(response.as_bytes()).unwrap();
        });
        (url, rx)
    }

    #[test]
    fn sends_the_request_and_reads_the_completion() {
        let (url, received) = fake_server("200 OK", r#"{"choices":[{"text":" 42","finish_reason":"length"}],"usage":{"completion_tokens":3}}"#);
        let request = Request {
            prompt: "x = ".into(),
            max_tokens: 7,
            temperature: 0.25,
            stop: vec!["\n".into()],
            suffix: Some(" }".into()),
            path: Some("src/main.rs".into()),
        };
        let completion = Client::new(&url).complete(&request).unwrap();
        assert_eq!(completion.text, " 42");
        assert_eq!(completion.finish_reason, "length");
        let sent: Value = serde_json::from_str(&received.recv().unwrap()).unwrap();
        assert_eq!(sent["prompt"], "x = ");
        assert_eq!(sent["max_tokens"], 7);
        assert_eq!(sent["temperature"], 0.25);
        assert_eq!(sent["stop"][0], "\n");
        assert_eq!(sent["path"], "src/main.rs");
        assert_eq!(sent["suffix"], " }");
    }

    #[test]
    fn leaves_the_path_out_when_there_is_none() {
        let (url, received) = fake_server("200 OK", r#"{"choices":[{"text":"","finish_reason":"stop"}]}"#);
        let request = Request { prompt: "a".into(), max_tokens: 1, temperature: 0.0, stop: vec![], suffix: None, path: None };
        Client::new(&url).complete(&request).unwrap();
        let sent: Value = serde_json::from_str(&received.recv().unwrap()).unwrap();
        assert!(sent.get("path").is_none());
        assert!(sent.get("suffix").is_none());
    }

    #[test]
    fn reports_server_errors_and_a_missing_server() {
        let (url, _received) = fake_server("500 Internal Server Error", r#"{"error":"boom"}"#);
        let request = Request { prompt: "a".into(), max_tokens: 1, temperature: 0.0, stop: vec![], suffix: None, path: None };
        let error = Client::new(&url).complete(&request).unwrap_err();
        assert!(error.contains("500") && error.contains("boom"), "{error}");
        let error = Client::new("http://127.0.0.1:1").complete(&request).unwrap_err();
        assert!(error.contains("cannot reach"), "{error}");
        assert!(!Client::new("http://127.0.0.1:1").healthy());
    }
}
