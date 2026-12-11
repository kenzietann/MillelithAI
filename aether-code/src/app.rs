//! Everything the chat does, without any drawing: the transcript, the input box, the commands and
//! how a question becomes a prompt for the model. The screen is in ui.rs.

use crate::client::{Completion, Request};
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use std::time::Instant;

pub const DEFAULT_SERVER: &str = "http://127.0.0.1:8089";

const CHAT_HEADER: &str = "# Chat with Aether Code\n\nAether Code is a friendly programming assistant. It answers each question directly, in two or three sentences, on the topic that was asked.\n\n**You:** What is a hash map?\n\n**Aether Code:** A hash map stores key-value pairs and finds a value by its key in constant time on average. It runs the key through a hash function to pick the slot where the value lives.\n\n**You:** How do I undo my last git commit but keep the changes?\n\n**Aether Code:** Run `git reset --soft HEAD~1`. The commit is removed, and its changes stay staged so you can commit them again.\n\n**You:** How do I read a whole file into a String in Rust?\n\n**Aether Code:** Use `std::fs::read_to_string(\"notes.txt\")`. It returns a `Result<String, std::io::Error>`, so handle the error with `?` or `unwrap()`.\n\n**You:** What does a CPU cache do?\n\n**Aether Code:** It keeps recently used data close to the processor, because reading from main memory is far slower. When the data is already in the cache, the CPU avoids waiting for memory.\n";
/// how much text of the conversation goes into one prompt (the model sees 2048 tokens)
const KEEP_CHARS: usize = 4800;
const CHAT_STOPS: [&str; 3] = ["\n\n**You:**", "\n**You:**", "**You:**"];
const CHAT_PATH: &str = "README.md";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Chat,
    Code,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Chat => "chat",
            Mode::Code => "code",
        }
    }
    fn other(self) -> Mode {
        match self {
            Mode::Chat => Mode::Code,
            Mode::Code => Mode::Chat,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
    Note,
    Error,
}

#[derive(Clone, Debug)]
pub struct Message {
    pub role: Role,
    pub label: String,
    pub text: String,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub temperature: f64,
    pub max_tokens: u32,
}

pub struct Pending {
    pub id: u64,
    pub started: Instant,
}

/// What the screen loop has to do after a key press.
#[derive(Debug, PartialEq)]
pub enum Action {
    None,
    Send(u64, Request),
}

#[derive(Debug, PartialEq)]
pub enum Command {
    Help,
    Clear,
    Quit,
    Mode(Mode),
    Temperature(f64),
    Tokens(u32),
    Path(Option<String>),
}

pub struct App {
    pub mode: Mode,
    pub messages: Vec<Message>,
    pub input: String,
    /// byte position of the cursor in `input`
    pub cursor: usize,
    /// how many lines the transcript is scrolled up from the bottom
    pub scroll: usize,
    pub pending: Option<Pending>,
    pub server: String,
    pub server_online: Option<bool>,
    pub path: Option<String>,
    pub quit: bool,
    chat: Settings,
    code: Settings,
    next_id: u64,
    history: Vec<(String, String)>,
    /// (text before the cursor, text after it) of the code prompt that is being answered
    code_parts: Option<(String, String)>,
    /// (before, completion, after) of the last code completion
    last_code: Option<(String, String, String)>,
}

pub const HELP: &str = "\
Chat mode wraps your question in a transcript, so the base model answers in turn.\n\
Code mode continues the code you type: a comment and a function line work best. Put the cursor in the middle of your code and it fills the gap there.\n\
\n\
Enter sends. Ctrl+J, Alt+Enter or Shift+Enter add a line. Tab switches mode.\n\
PageUp/PageDown scroll. Esc stops a running answer. Ctrl+C quits.\n\
Ctrl+Y puts the last code prompt and its completion back into the input.\n\
\n\
/mode chat|code   /temp 0.3   /tokens 128   /path src/main.rs (or /path auto)\n\
/clear   /help   /quit";

impl App {
    pub fn new(server: &str) -> Self {
        let mut app = App {
            mode: Mode::Chat,
            messages: Vec::new(),
            input: String::new(),
            cursor: 0,
            scroll: 0,
            pending: None,
            server: server.to_string(),
            server_online: None,
            path: None,
            quit: false,
            chat: Settings { temperature: 0.5, max_tokens: 256 },
            code: Settings { temperature: 0.3, max_tokens: 128 },
            next_id: 1,
            history: Vec::new(),
            code_parts: None,
            last_code: None,
        };
        app.note("Aether Code (489M parameters) is a base model: it continues text, it does not follow instructions well, and it is often wrong about facts. It is best at short, common code. Type /help.");
        app
    }

    pub fn settings(&self) -> Settings {
        match self.mode {
            Mode::Chat => self.chat,
            Mode::Code => self.code,
        }
    }

    fn settings_mut(&mut self) -> &mut Settings {
        match self.mode {
            Mode::Chat => &mut self.chat,
            Mode::Code => &mut self.code,
        }
    }

    pub fn note(&mut self, text: &str) {
        self.push(Role::Note, "note", text);
    }

    fn push(&mut self, role: Role, label: &str, text: &str) {
        self.messages.push(Message { role, label: label.to_string(), text: text.to_string() });
        self.scroll = 0;
    }

    pub fn busy(&self) -> bool {
        self.pending.is_some()
    }

    // ---- the input box ----

    pub fn insert_str(&mut self, text: &str) {
        let text = text.replace("\r\n", "\n").replace('\r', "\n");
        self.input.insert_str(self.cursor, &text);
        self.cursor += text.len();
    }

    pub fn insert_char(&mut self, ch: char) {
        self.input.insert(self.cursor, ch);
        self.cursor += ch.len_utf8();
    }

    pub fn backspace(&mut self) {
        if let Some(ch) = self.input[..self.cursor].chars().next_back() {
            self.cursor -= ch.len_utf8();
            self.input.remove(self.cursor);
        }
    }

    pub fn delete(&mut self) {
        if self.cursor < self.input.len() {
            self.input.remove(self.cursor);
        }
    }

    pub fn left(&mut self) {
        if let Some(ch) = self.input[..self.cursor].chars().next_back() {
            self.cursor -= ch.len_utf8();
        }
    }

    pub fn right(&mut self) {
        if let Some(ch) = self.input[self.cursor..].chars().next() {
            self.cursor += ch.len_utf8();
        }
    }

    pub fn home(&mut self) {
        self.cursor = self.input[..self.cursor].rfind('\n').map_or(0, |i| i + 1);
    }

    pub fn end(&mut self) {
        self.cursor += self.input[self.cursor..].find('\n').unwrap_or(self.input.len() - self.cursor);
    }

    pub fn clear_input(&mut self) {
        self.input.clear();
        self.cursor = 0;
    }

    // ---- sending and receiving ----

    pub fn toggle_mode(&mut self) {
        self.mode = self.mode.other();
        let text = format!("mode: {}", self.mode.name());
        self.note(&text);
    }

    /// Enter: run a command, or turn the input into a request for the model.
    pub fn submit(&mut self) -> Action {
        let line = self.input.trim_end().to_string();
        if line.trim().is_empty() {
            return Action::None;
        }
        if let Some(result) = parse_command(&line) {
            self.clear_input();
            match result {
                Ok(command) => self.run_command(command),
                Err(message) => self.push(Role::Error, "error", &message),
            }
            return Action::None;
        }
        if self.busy() {
            self.note("still writing the last answer: wait for it, or press Esc to stop it");
            return Action::None;
        }
        let cursor = self.cursor;
        self.clear_input();
        let id = self.next_id;
        self.next_id += 1;
        let settings = self.settings();
        let request = match self.mode {
            Mode::Chat => {
                self.push(Role::User, "you", &line);
                Request {
                    prompt: chat_prompt(&self.history, &line),
                    max_tokens: settings.max_tokens,
                    temperature: settings.temperature,
                    stop: CHAT_STOPS.iter().map(|s| s.to_string()).collect(),
                    suffix: None,
                    path: Some(CHAT_PATH.to_string()),
                }
            }
            Mode::Code => {
                // the cursor marks the gap: the model writes what goes between the two parts
                let (before, after) = line.split_at(cursor.min(line.len()));
                let shown = if after.is_empty() { line.clone() } else { format!("{before}█{after}") };
                self.push(Role::User, "prompt", &shown);
                self.code_parts = Some((before.to_string(), after.to_string()));
                Request {
                    prompt: before.to_string(),
                    max_tokens: settings.max_tokens,
                    temperature: settings.temperature,
                    stop: Vec::new(),
                    suffix: if after.is_empty() { None } else { Some(after.to_string()) },
                    path: self.path.clone(),
                }
            }
        };
        self.pending = Some(Pending { id, started: Instant::now() });
        Action::Send(id, request)
    }

    /// The server answered request `id` (or failed). An answer for a request we stopped is dropped.
    pub fn finish(&mut self, id: u64, result: Result<Completion, String>) {
        if self.pending.as_ref().map(|p| p.id) != Some(id) {
            return;
        }
        let prompt_text = self.messages.iter().rev().find(|m| m.role == Role::User).map(|m| m.text.clone()).unwrap_or_default();
        self.pending = None;
        match result {
            Err(message) => {
                self.server_online = Some(false);
                self.push(Role::Error, "error", &message);
            }
            Ok(completion) => {
                self.server_online = Some(true);
                match self.mode {
                    Mode::Chat => {
                        let reply = clean_reply(&completion.text);
                        if reply.is_empty() {
                            self.note("the model wrote nothing: try rephrasing, or a higher /temp");
                        } else {
                            self.history.push((prompt_text, reply.clone()));
                            self.push(Role::Assistant, "aether", &reply);
                        }
                    }
                    Mode::Code => {
                        if completion.text.trim().is_empty() {
                            self.note("nothing came back. Give it more to go on: a comment that says what the code should do, then the function line.");
                        } else {
                            let (before, after) = self.code_parts.clone().unwrap_or((prompt_text, String::new()));
                            // with code after the cursor the server already stops at it
                            let shown = if after.is_empty() { trim_to_block(&before, &completion.text) } else { completion.text.clone() };
                            self.last_code = Some((before, shown.clone(), after));
                            let label = format!("completion ({})", completion.finish_reason);
                            self.push(Role::Assistant, &label, shown.trim_end());
                        }
                    }
                }
            }
        }
    }

    /// Esc: forget the request that is running. (The server finishes it, the answer is dropped.)
    pub fn cancel(&mut self) {
        if self.pending.take().is_some() {
            self.note("stopped");
        }
    }

    fn run_command(&mut self, command: Command) {
        match command {
            Command::Help => self.note(HELP),
            Command::Clear => {
                self.messages.clear();
                self.history.clear();
                self.last_code = None;
                self.code_parts = None;
                self.scroll = 0;
            }
            Command::Quit => self.quit = true,
            Command::Mode(mode) => {
                self.mode = mode;
                let text = format!("mode: {}", mode.name());
                self.note(&text);
            }
            Command::Temperature(value) => {
                self.settings_mut().temperature = value;
                let text = format!("temperature for {} mode: {value}", self.mode.name());
                self.note(&text);
            }
            Command::Tokens(value) => {
                self.settings_mut().max_tokens = value;
                let text = format!("longest answer in {} mode: {value} tokens", self.mode.name());
                self.note(&text);
            }
            Command::Path(path) => {
                let text = match &path {
                    Some(p) => format!("the model will be told it is editing {p}"),
                    None => "the file type is guessed from the code".to_string(),
                };
                self.path = path;
                self.note(&text);
            }
        }
    }

    /// Ctrl+Y: the last code prompt and its completion become the input, to keep going.
    pub fn take_last_code(&mut self) {
        if let Some((before, completion, after)) = self.last_code.clone() {
            self.cursor = before.len() + completion.len();
            self.input = format!("{before}{completion}{after}");
        }
    }

    // ---- scrolling ----

    pub fn scroll_up(&mut self, lines: usize) {
        self.scroll = self.scroll.saturating_add(lines);
    }

    pub fn scroll_down(&mut self, lines: usize) {
        self.scroll = self.scroll.saturating_sub(lines);
    }

    // ---- keys ----

    pub fn on_key(&mut self, key: KeyEvent) -> Action {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let newline_modifier = key.modifiers.intersects(KeyModifiers::SHIFT | KeyModifiers::ALT);
        match key.code {
            KeyCode::Char('c') if ctrl => {
                if self.busy() {
                    self.cancel();
                } else {
                    self.quit = true;
                }
            }
            KeyCode::Char('d') if ctrl => self.quit = true,
            KeyCode::Char('j') if ctrl => self.insert_char('\n'),
            KeyCode::Char('u') if ctrl => self.clear_input(),
            KeyCode::Char('y') if ctrl => self.take_last_code(),
            KeyCode::Char('l') if ctrl => self.run_command(Command::Clear),
            KeyCode::Char('a') if ctrl => self.home(),
            KeyCode::Char('e') if ctrl => self.end(),
            KeyCode::Enter if newline_modifier => self.insert_char('\n'),
            KeyCode::Enter => return self.submit(),
            KeyCode::Esc => self.cancel(),
            KeyCode::Tab => self.toggle_mode(),
            KeyCode::Backspace => self.backspace(),
            KeyCode::Delete => self.delete(),
            KeyCode::Left => self.left(),
            KeyCode::Right => self.right(),
            KeyCode::Home => self.home(),
            KeyCode::End => self.end(),
            KeyCode::PageUp => self.scroll_up(10),
            KeyCode::PageDown => self.scroll_down(10),
            KeyCode::Char(ch) if !ctrl => self.insert_char(ch),
            _ => {}
        }
        Action::None
    }
}

// ---- prompts ----

/// The conversation as a markdown transcript that ends where the assistant's answer begins. The
/// oldest turns are dropped first so the prompt stays well inside the model's 2048 tokens.
pub fn chat_prompt(history: &[(String, String)], question: &str) -> String {
    let ending = format!("\n**You:** {question}\n\n**Aether Code:**");
    let mut turns: Vec<String> =
        history.iter().map(|(q, a)| format!("\n**You:** {q}\n\n**Aether Code:** {a}\n")).collect();
    let mut total = CHAT_HEADER.len() + ending.len() + turns.iter().map(String::len).sum::<usize>();
    while total > KEEP_CHARS && !turns.is_empty() {
        total -= turns.remove(0).len();
    }
    format!("{CHAT_HEADER}{}{ending}", turns.concat())
}

/// The model has no end-of-answer marker, so it may start the next "You:" turn itself: cut there.
pub fn clean_reply(text: &str) -> String {
    let cut = text.find("**You:**").map_or(text, |i| &text[..i]);
    cut.trim().to_string()
}

/// `None` when the line is not a command at all (code starting with `//` or `/*` is not one).
pub fn parse_command(line: &str) -> Option<Result<Command, String>> {
    let line = line.trim();
    let rest = line.strip_prefix('/')?;
    let mut parts = rest.split_whitespace();
    let word = parts.next()?;
    if !word.chars().all(|c| c.is_ascii_alphabetic()) || line.contains('\n') {
        return None;
    }
    let argument = parts.next();
    Some(match (word, argument) {
        ("help", _) => Ok(Command::Help),
        ("clear", _) => Ok(Command::Clear),
        ("quit" | "exit", _) => Ok(Command::Quit),
        ("mode", Some("chat")) => Ok(Command::Mode(Mode::Chat)),
        ("mode", Some("code")) => Ok(Command::Mode(Mode::Code)),
        ("mode", _) => Err("usage: /mode chat or /mode code".to_string()),
        ("temp", Some(value)) => match value.parse::<f64>() {
            Ok(v) if (0.0..=2.0).contains(&v) => Ok(Command::Temperature(v)),
            _ => Err("usage: /temp 0.3 (a number from 0 to 2)".to_string()),
        },
        ("tokens", Some(value)) => match value.parse::<u32>() {
            Ok(v) if (1..=1024).contains(&v) => Ok(Command::Tokens(v)),
            _ => Err("usage: /tokens 128 (1 to 1024)".to_string()),
        },
        ("path", Some("auto")) => Ok(Command::Path(None)),
        ("path", Some(path)) => Ok(Command::Path(Some(path.to_string()))),
        ("temp" | "tokens" | "path", None) => Err(format!("/{word} needs a value, try /help")),
        _ => Err(format!("unknown command /{word}, try /help")),
    })
}

/// In code mode the model keeps writing the next function. When the prompt opens a block (it ends
/// with `{`), keep only the text up to the brace that closes it. Anything else is left as it is.
pub fn trim_to_block(prompt: &str, completion: &str) -> String {
    if !prompt.trim_end().ends_with('{') {
        return completion.to_string();
    }
    match end_of_block(completion) {
        Some(end) => completion[..end].to_string(),
        None => completion.to_string(),
    }
}

/// Byte position just after the brace that closes the block we start inside. Braces in strings,
/// characters and comments do not count, and a lifetime like `'a` is not a character.
fn end_of_block(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut depth = 1;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'/' if bytes.get(i + 1) == Some(&b'/') => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if bytes.get(i + 1) == Some(&b'*') => i += text[i + 2..].find("*/")? + 4,
            quote @ (b'"' | b'`') => {
                i += 1;
                while i < bytes.len() && bytes[i] != quote {
                    i += if bytes[i] == b'\\' { 2 } else { 1 };
                }
                if i >= bytes.len() {
                    return None;
                }
                i += 1;
            }
            b'\'' => {
                // a string or character when a closing quote follows on the same line, else a lifetime
                let line_end = bytes[i + 1..].iter().position(|&c| c == b'\'' || c == b'\n');
                i = match line_end {
                    Some(offset) if bytes[i + 1 + offset] == b'\'' => i + 1 + offset + 1,
                    _ => i + 1,
                };
            }
            b'{' => {
                depth += 1;
                i += 1;
            }
            b'}' => {
                depth -= 1;
                i += 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => i += 1,
        }
    }
    None
}

// ---- wrapping ----

/// Breaks every line after `width` characters, exactly where the terminal would. Used for the input
/// box, so the cursor can be placed. A trailing newline gives a last empty line.
pub fn hard_wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut rows = Vec::new();
    for line in text.split('\n') {
        let chars: Vec<char> = line.chars().collect();
        if chars.is_empty() {
            rows.push(String::new());
        }
        for chunk in chars.chunks(width) {
            rows.push(chunk.iter().collect());
        }
    }
    rows
}

/// Wraps at spaces where it can (for the transcript), keeps the indentation of code lines.
pub fn word_wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut rows = Vec::new();
    for line in text.replace('\t', "    ").split('\n') {
        let line = line.trim_end();
        let mut rest: Vec<char> = line.chars().collect();
        if rest.is_empty() {
            rows.push(String::new());
            continue;
        }
        let indent: String = rest.iter().take_while(|c| **c == ' ').collect();
        let indent_width = if indent.chars().count() < width / 2 { indent.chars().count() } else { 0 };
        let mut first = true;
        while rest.len() > width {
            let room = width - if first { 0 } else { indent_width };
            let split = rest[..=room.min(rest.len() - 1)]
                .iter()
                .rposition(|c| *c == ' ')
                .filter(|p| *p > room / 3)
                .unwrap_or(room);
            let head: String = rest[..split].iter().collect();
            rows.push(if first { head } else { format!("{}{}", " ".repeat(indent_width), head.trim_start_matches(' ')) });
            rest = rest[split..].iter().copied().skip_while(|c| *c == ' ').collect();
            first = false;
        }
        let tail: String = rest.iter().collect();
        rows.push(if first { tail } else { format!("{}{}", " ".repeat(indent_width), tail) });
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::crossterm::event::KeyEvent;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn type_text(app: &mut App, text: &str) {
        for ch in text.chars() {
            app.on_key(key(KeyCode::Char(ch)));
        }
    }

    fn completion(text: &str) -> Completion {
        Completion { text: text.into(), finish_reason: "stop".into(), tokens: 5 }
    }

    #[test]
    fn chat_prompt_ends_where_the_answer_starts() {
        let prompt = chat_prompt(&[("hi".into(), "hello".into())], "what is Rust?");
        assert!(prompt.starts_with("# Chat with Aether Code"));
        assert!(prompt.contains("**You:** hi\n\n**Aether Code:** hello\n"));
        assert!(prompt.ends_with("**You:** what is Rust?\n\n**Aether Code:**"));
    }

    #[test]
    fn chat_prompt_drops_the_oldest_turns_when_it_gets_long() {
        let long = "x".repeat(1500);
        let history: Vec<(String, String)> = (0..6).map(|i| (format!("q{i} {long}"), format!("a{i}"))).collect();
        let prompt = chat_prompt(&history, "now");
        assert!(prompt.len() <= KEEP_CHARS + 100, "{}", prompt.len());
        assert!(!prompt.contains("q0 "), "the oldest turn is gone");
        assert!(prompt.contains("q5 "), "the newest turn stays");
        assert!(prompt.starts_with("# Chat with Aether Code"), "the header always stays");
    }

    #[test]
    fn replies_are_cut_where_the_model_starts_the_next_turn() {
        assert_eq!(clean_reply("  Use a Vec.\n\n**You:** thanks"), "Use a Vec.");
        assert_eq!(clean_reply("plain"), "plain");
        assert_eq!(clean_reply("**You:** only"), "");
    }

    #[test]
    fn commands_are_recognised_and_code_comments_are_not() {
        assert_eq!(parse_command("/help"), Some(Ok(Command::Help)));
        assert_eq!(parse_command("/mode code"), Some(Ok(Command::Mode(Mode::Code))));
        assert_eq!(parse_command("/temp 0.7"), Some(Ok(Command::Temperature(0.7))));
        assert_eq!(parse_command("/tokens 64"), Some(Ok(Command::Tokens(64))));
        assert_eq!(parse_command("/path auto"), Some(Ok(Command::Path(None))));
        assert_eq!(parse_command("/path src/a.rs"), Some(Ok(Command::Path(Some("src/a.rs".into())))));
        assert!(matches!(parse_command("/temp 9"), Some(Err(_))));
        assert!(matches!(parse_command("/tokens 0"), Some(Err(_))));
        assert!(matches!(parse_command("/nope"), Some(Err(_))));
        assert!(matches!(parse_command("/temp"), Some(Err(_))));
        assert_eq!(parse_command("// a comment"), None);
        assert_eq!(parse_command("/* block */"), None);
        assert_eq!(parse_command("/// doc"), None);
        assert_eq!(parse_command("hello"), None);
        assert_eq!(parse_command("/help\nmore code"), None);
    }

    #[test]
    fn code_completions_stop_where_the_opened_block_closes() {
        let rust = "\n    let mut sum = 0;\n    for n in nums { sum += n; }\n    sum\n}\n\nfn next() {}";
        assert_eq!(trim_to_block("fn f() {", rust), "\n    let mut sum = 0;\n    for n in nums { sum += n; }\n    sum\n}");
        assert_eq!(trim_to_block("fn f() {  ", "x }\nrest"), "x }");
        assert_eq!(trim_to_block("const a = ", "1;\nconst b = 2;"), "1;\nconst b = 2;", "no open block: untouched");
        assert_eq!(trim_to_block("fn f() {", "\n    let s = \"}\";\n}\nmore"), "\n    let s = \"}\";\n}");
        assert_eq!(trim_to_block("fn f() {", "\n    let c = '}';\n}\nmore"), "\n    let c = '}';\n}");
        assert_eq!(trim_to_block("fn f<'a>() {", "\n    let x: &'a str = \"hi\";\n}\nmore"), "\n    let x: &'a str = \"hi\";\n}");
        assert_eq!(trim_to_block("f() {", "\n  // }\n  1\n}\nmore"), "\n  // }\n  1\n}");
        assert_eq!(trim_to_block("f() {", "\n  `a{b`\n}\nmore"), "\n  `a{b`\n}");
        assert_eq!(trim_to_block("f() {", "\n  if (a) { b }\n}\nmore"), "\n  if (a) { b }\n}");
        assert_eq!(trim_to_block("f() {", "\n  never closes {"), "\n  never closes {", "unfinished: shown as it is");
    }

    #[test]
    fn hard_wrap_matches_the_terminal() {
        assert_eq!(hard_wrap("abcdef", 4), vec!["abcd", "ef"]);
        assert_eq!(hard_wrap("a\n\nb", 4), vec!["a", "", "b"]);
        assert_eq!(hard_wrap("ab\n", 4), vec!["ab", ""]);
        assert_eq!(hard_wrap("", 4), vec![""]);
    }

    #[test]
    fn word_wrap_breaks_at_spaces_and_keeps_code_indentation() {
        assert_eq!(word_wrap("the quick brown fox", 10), vec!["the quick", "brown fox"]);
        assert_eq!(word_wrap("abcdefghijkl", 5), vec!["abcde", "fghij", "kl"]);
        let rows = word_wrap("    let value = compute(first, second, third);", 24);
        assert!(rows.iter().all(|r| r.chars().count() <= 24), "{rows:?}");
        assert!(rows[1].starts_with("    "), "wrapped code keeps its indent: {rows:?}");
        assert_eq!(word_wrap("a\n\nb", 10), vec!["a", "", "b"]);
    }

    #[test]
    fn typing_editing_and_multibyte_characters() {
        let mut app = App::new("x");
        type_text(&mut app, "héllo");
        app.left();
        app.left();
        app.backspace();
        assert_eq!(app.input, "hélo");
        app.home();
        app.insert_char('>');
        app.end();
        app.insert_char('<');
        assert_eq!(app.input, ">hélo<");
        app.on_key(KeyEvent::new(KeyCode::Char('j'), KeyModifiers::CONTROL));
        app.insert_str("a\r\nb");
        assert_eq!(app.input, ">hélo<\na\nb");
        app.on_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        assert!(app.input.is_empty() && app.cursor == 0);
    }

    #[test]
    fn enter_sends_a_chat_request_and_the_answer_joins_the_history() {
        let mut app = App::new("x");
        type_text(&mut app, "what is a Vec?");
        let Action::Send(id, request) = app.on_key(key(KeyCode::Enter)) else { panic!("expected a request") };
        assert!(app.input.is_empty() && app.busy());
        assert!(request.prompt.ends_with("**You:** what is a Vec?\n\n**Aether Code:**"));
        assert_eq!(request.path.as_deref(), Some("README.md"));
        assert!(request.stop.iter().any(|s| s.contains("**You:**")));
        app.finish(id, Ok(completion(" A growable array.\n\n**You:** next")));
        assert!(!app.busy());
        let last = app.messages.last().unwrap();
        assert_eq!((last.role, last.text.as_str()), (Role::Assistant, "A growable array."));
        type_text(&mut app, "and a slice?");
        let Action::Send(_, second) = app.on_key(key(KeyCode::Enter)) else { panic!() };
        assert!(second.prompt.contains("**You:** what is a Vec?\n\n**Aether Code:** A growable array."));
    }

    #[test]
    fn code_mode_sends_the_raw_text_with_the_chosen_file_type() {
        let mut app = App::new("x");
        app.on_key(key(KeyCode::Tab));
        assert_eq!(app.mode, Mode::Code);
        type_text(&mut app, "/path src/lib.rs");
        assert_eq!(app.on_key(key(KeyCode::Enter)), Action::None);
        type_text(&mut app, "fn main() {\n    ");
        let Action::Send(id, request) = app.on_key(key(KeyCode::Enter)) else { panic!() };
        assert_eq!(request.prompt, "fn main() {");
        assert_eq!(request.path.as_deref(), Some("src/lib.rs"));
        assert!(request.stop.is_empty() && request.suffix.is_none());
        assert_eq!(request.temperature, 0.3);
        app.finish(id, Ok(completion("\n    println!(\"hi\");\n}")));
        app.take_last_code();
        assert_eq!(app.input, "fn main() {\n    println!(\"hi\");\n}");
        assert_eq!(app.cursor, app.input.len());
    }

    #[test]
    fn code_mode_fills_the_gap_at_the_cursor() {
        let mut app = App::new("x");
        app.toggle_mode();
        type_text(&mut app, "for (let i = 0; i < 10; i++) { if(i % 2 }");
        app.left();
        app.left();
        let Action::Send(id, request) = app.on_key(key(KeyCode::Enter)) else { panic!() };
        assert_eq!(request.prompt, "for (let i = 0; i < 10; i++) { if(i % 2");
        assert_eq!(request.suffix.as_deref(), Some(" }"));
        assert!(app.messages.last().unwrap().text.contains("2█ }"), "the gap is shown");
        app.finish(id, Ok(completion(" === 0) { console.log(i); }")));
        assert!(app.messages.last().unwrap().text.contains("=== 0"), "not cut: the server stops at the suffix");
        app.take_last_code();
        assert_eq!(app.input, "for (let i = 0; i < 10; i++) { if(i % 2 === 0) { console.log(i); } }");
        assert_eq!(&app.input[app.cursor..], " }", "the cursor is after the completion");
    }

    #[test]
    fn a_stopped_request_is_ignored_when_it_finishes() {
        let mut app = App::new("x");
        type_text(&mut app, "hello");
        let Action::Send(id, _) = app.on_key(key(KeyCode::Enter)) else { panic!() };
        app.on_key(key(KeyCode::Esc));
        assert!(!app.busy());
        let before = app.messages.len();
        app.finish(id, Ok(completion("late")));
        assert_eq!(app.messages.len(), before);
    }

    #[test]
    fn a_second_question_waits_for_the_first_and_errors_mark_the_server_offline() {
        let mut app = App::new("x");
        type_text(&mut app, "one");
        let Action::Send(id, _) = app.on_key(key(KeyCode::Enter)) else { panic!() };
        type_text(&mut app, "two");
        assert_eq!(app.on_key(key(KeyCode::Enter)), Action::None);
        assert_eq!(app.input, "two", "the text stays in the box");
        app.finish(id, Err("cannot reach the server".into()));
        assert_eq!(app.server_online, Some(false));
        assert_eq!(app.messages.last().unwrap().role, Role::Error);
    }

    #[test]
    fn settings_belong_to_the_mode_and_ctrl_c_quits_only_when_idle() {
        let mut app = App::new("x");
        type_text(&mut app, "/temp 0.9");
        app.on_key(key(KeyCode::Enter));
        assert_eq!(app.settings().temperature, 0.9);
        app.toggle_mode();
        assert_eq!(app.settings().temperature, 0.3, "code mode keeps its own");
        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        type_text(&mut app, "x");
        app.on_key(key(KeyCode::Enter));
        app.on_key(ctrl_c);
        assert!(!app.quit && !app.busy(), "the first Ctrl+C stops the answer");
        app.on_key(ctrl_c);
        assert!(app.quit);
    }

    #[test]
    fn scrolling_and_clearing() {
        let mut app = App::new("x");
        app.scroll_up(25);
        app.scroll_down(10);
        assert_eq!(app.scroll, 15);
        app.scroll_down(99);
        assert_eq!(app.scroll, 0);
        type_text(&mut app, "/clear");
        app.on_key(key(KeyCode::Enter));
        assert!(app.messages.is_empty());
    }
}
