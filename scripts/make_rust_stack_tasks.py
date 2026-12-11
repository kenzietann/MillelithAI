"""Writes the stack benchmark for Aether Code: Rust tasks that use Axum, Tokio, Serde, thiserror and anyhow.

  python -m scripts.make_rust_stack_tasks data/bench/rust_stack_tasks.jsonl
  python -m scripts.self_improve validate data/bench/rust_stack_tasks.jsonl    # runs every reference with cargo

Each task gives the model real context, like an editor does: the `use` lines and the types that sit above the
cursor, a comment, and a function header. The model writes the body (a prompt may end in the middle of a file; an
optional "after" text finishes the file). A hidden test then runs the code. Axum handlers are tested in-process
with tower's `oneshot`, so no server or network is needed. Everything is written by us: no outside text.

The language tag is "rsx" (Rust with crates): scripts/rust_stack_runner.py compiles it with cargo, offline.
These tasks are for MEASURING models (before and after more training), not for training.
"""

import json
import sys
from pathlib import Path


def stack(name, comment, pre, header, body, tests, close="}", after=""):
    """pre: the code above the comment (uses, types, helpers). header: the item up to its opening brace."""
    return dict(
        name=name, lang="rsx",
        prompt=f"{pre}\n// {comment}\n{header} {{\n",
        reference="\n" + body.strip("\n") + "\n" + close,
        tests=tests, after=after,
    )


def get(path):
    return f'app.clone().oneshot(Request::get("{path}").body(Body::empty()).unwrap()).await.unwrap()'


def text_of(response):
    return f"String::from_utf8({response}.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap()"


def axum_tasks():
    return [
        stack("route_health", "GET /health answers with the health handler.",
              'use axum::{routing::get, Router};\n\nasync fn health() -> &\'static str {\n    "ok"\n}\n',
              "pub fn app() -> Router", '    Router::new().route("/health", get(health))',
              f'let app = app();\nlet response = {get("/health")};\nassert_eq!(response.status(), StatusCode::OK);\n'
              f'assert_eq!({text_of("response")}, "ok");'),
        stack("route_path_param", "GET /hello/:name greets the name from the path.",
              'use axum::{extract::Path, routing::get, Router};\n\nasync fn hello(Path(name): Path<String>) -> String {\n    format!("hello {name}")\n}\n',
              "pub fn app() -> Router", '    Router::new().route("/hello/:name", get(hello))',
              f'let app = app();\nlet response = {get("/hello/ann")};\nassert_eq!({text_of("response")}, "hello ann");'),
        stack("json_echo_upper", "Echo the message back with its text in upper case.",
              'use axum::{routing::post, Json, Router};\nuse serde::{Deserialize, Serialize};\n\n'
              '#[derive(Deserialize, Serialize)]\nstruct Message {\n    text: String,\n}\n',
              "async fn echo(Json(message): Json<Message>) -> Json<Message>",
              "    Json(Message { text: message.text.to_uppercase() })",
              'let app = app();\nlet request = Request::post("/echo").header("content-type", "application/json")\n'
              '    .body(Body::from(r#"{"text":"hi"}"#)).unwrap();\nlet response = app.oneshot(request).await.unwrap();\n'
              'assert_eq!(response.status(), StatusCode::OK);\n'
              'let value: serde_json::Value = serde_json::from_str(&' + text_of("response") + ').unwrap();\n'
              'assert_eq!(value["text"], "HI");',
              after='\n\npub fn app() -> Router {\n    Router::new().route("/echo", post(echo))\n}'),
        stack("query_paging", "Page defaults to 1 and per_page to 10 when the query string leaves them out.",
              'use axum::{extract::Query, routing::get, Router};\nuse serde::Deserialize;\n\n'
              '#[derive(Deserialize)]\nstruct Page {\n    page: Option<u32>,\n    per_page: Option<u32>,\n}\n',
              "async fn list(Query(params): Query<Page>) -> String",
              '    format!("{}/{}", params.page.unwrap_or(1), params.per_page.unwrap_or(10))',
              f'let app = app();\nlet first = {get("/items")};\nassert_eq!({text_of("first")}, "1/10");\n'
              f'let second = {get("/items?page=3&per_page=5")};\nassert_eq!({text_of("second")}, "3/5");',
              after='\n\npub fn app() -> Router {\n    Router::new().route("/items", get(list))\n}'),
        stack("state_hit_counter", "Count the hits in the shared state and answer with the new total.",
              'use axum::{extract::State, routing::get, Router};\nuse std::sync::{atomic::{AtomicUsize, Ordering}, Arc};\n\n'
              '#[derive(Default)]\nstruct AppState {\n    hits: AtomicUsize,\n}\n',
              "async fn hit(State(state): State<Arc<AppState>>) -> String",
              "    let total = state.hits.fetch_add(1, Ordering::SeqCst) + 1;\n    total.to_string()",
              f'let app = app();\nlet first = {get("/hit")};\nassert_eq!({text_of("first")}, "1");\n'
              f'let second = {get("/hit")};\nassert_eq!({text_of("second")}, "2");',
              after='\n\npub fn app() -> Router {\n    Router::new().route("/hit", get(hit)).with_state(Arc::new(AppState::default()))\n}'),
        stack("created_status", "Answer 201 Created with the JSON body {\"id\": 1}.",
              'use axum::{http::StatusCode, routing::post, Json, Router};\nuse serde_json::{json, Value};\n',
              "async fn create() -> (StatusCode, Json<Value>)",
              '    (StatusCode::CREATED, Json(json!({ "id": 1 })))',
              'let app = app();\nlet response = app.oneshot(Request::post("/items").body(Body::empty()).unwrap()).await.unwrap();\n'
              'assert_eq!(response.status(), StatusCode::CREATED);\n'
              'let value: serde_json::Value = serde_json::from_str(&' + text_of("response") + ').unwrap();\n'
              'assert_eq!(value["id"], 1);',
              after='\n\npub fn app() -> Router {\n    Router::new().route("/items", post(create))\n}'),
        stack("error_into_response", "NotFound is a 404 with the text \"not found\"; Invalid(message) is a 400 with the message.",
              'use axum::{http::StatusCode, response::{IntoResponse, Response}, routing::get, Router};\n\n'
              'enum AppError {\n    NotFound,\n    Invalid(String),\n}\n',
              "impl IntoResponse for AppError {\n    fn into_response(self) -> Response",
              "        match self {\n            AppError::NotFound => (StatusCode::NOT_FOUND, \"not found\".to_string()).into_response(),\n"
              "            AppError::Invalid(message) => (StatusCode::BAD_REQUEST, message).into_response(),\n        }",
              f'let app = app();\nlet missing = {get("/missing")};\nassert_eq!(missing.status(), StatusCode::NOT_FOUND);\n'
              f'assert_eq!({text_of("missing")}, "not found");\nlet bad = {get("/bad")};\n'
              f'assert_eq!(bad.status(), StatusCode::BAD_REQUEST);\nassert_eq!({text_of("bad")}, "no way");',
              close="    }",
              after='\n}\n\nasync fn missing() -> Result<String, AppError> {\n    Err(AppError::NotFound)\n}\n\n'
                    'async fn bad() -> Result<String, AppError> {\n    Err(AppError::Invalid("no way".into()))\n}\n\n'
                    'pub fn app() -> Router {\n    Router::new().route("/missing", get(missing)).route("/bad", get(bad))\n}'),
        stack("middleware_header", "Run the next handler, then add the header x-powered-by: aether to its response.",
              'use axum::{extract::Request, http::HeaderValue, middleware::{self, Next}, response::Response, routing::get, Router};\n',
              "async fn add_header(request: Request, next: Next) -> Response",
              '    let mut response = next.run(request).await;\n    response.headers_mut().insert("x-powered-by", HeaderValue::from_static("aether"));\n    response',
              f'let app = app();\nlet response = {get("/")};\nassert_eq!(response.headers()["x-powered-by"], "aether");\n'
              f'assert_eq!({text_of("response")}, "hi");',
              after='\n\nasync fn index() -> &\'static str {\n    "hi"\n}\n\npub fn app() -> Router {\n'
                    '    Router::new().route("/", get(index)).layer(middleware::from_fn(add_header))\n}'),
        stack("nest_api", "Mount the api router under the /api prefix.",
              'use axum::{routing::get, Router};\n\nasync fn users() -> &\'static str {\n    "users"\n}\n\n'
              'fn api() -> Router {\n    Router::new().route("/users", get(users))\n}\n',
              "pub fn app() -> Router", '    Router::new().nest("/api", api())',
              f'let app = app();\nlet nested = {get("/api/users")};\nassert_eq!({text_of("nested")}, "users");\n'
              f'let plain = {get("/users")};\nassert_eq!(plain.status(), StatusCode::NOT_FOUND);'),
        stack("fallback_not_found", "Everything that is not the home page falls back to the not_found handler.",
              'use axum::{http::StatusCode, routing::get, Router};\n\nasync fn index() -> &\'static str {\n    "home"\n}\n\n'
              'async fn not_found() -> (StatusCode, &\'static str) {\n    (StatusCode::NOT_FOUND, "nothing here")\n}\n',
              "pub fn app() -> Router", '    Router::new().route("/", get(index)).fallback(not_found)',
              f'let app = app();\nlet home = {get("/")};\nassert_eq!({text_of("home")}, "home");\n'
              f'let other = {get("/nope")};\nassert_eq!(other.status(), StatusCode::NOT_FOUND);\nassert_eq!({text_of("other")}, "nothing here");'),
        stack("result_user_lookup", "User 1 is ann; any other id is a 404.",
              'use axum::{extract::Path, http::StatusCode, routing::get, Json, Router};\nuse serde::Serialize;\n\n'
              '#[derive(Serialize)]\nstruct User {\n    id: u32,\n    name: String,\n}\n',
              "async fn get_user(Path(id): Path<u32>) -> Result<Json<User>, StatusCode>",
              '    if id == 1 {\n        Ok(Json(User { id, name: "ann".to_string() }))\n    } else {\n        Err(StatusCode::NOT_FOUND)\n    }',
              f'let app = app();\nlet found = {get("/users/1")};\nassert_eq!(found.status(), StatusCode::OK);\n'
              'let value: serde_json::Value = serde_json::from_str(&' + text_of("found") + ').unwrap();\n'
              f'assert_eq!(value["name"], "ann");\nlet missing = {get("/users/2")};\nassert_eq!(missing.status(), StatusCode::NOT_FOUND);',
              after='\n\npub fn app() -> Router {\n    Router::new().route("/users/:id", get(get_user))\n}'),
        stack("shared_names_list", "Store the posted name in the shared list and answer 201 Created.",
              'use axum::{extract::State, http::StatusCode, routing::{get, post}, Json, Router};\nuse std::sync::{Arc, Mutex};\n\n'
              'type Names = Arc<Mutex<Vec<String>>>;\n',
              "async fn add_name(State(names): State<Names>, Json(name): Json<String>) -> StatusCode",
              "    names.lock().unwrap().push(name);\n    StatusCode::CREATED",
              'let app = app();\nlet request = Request::post("/names").header("content-type", "application/json")\n'
              '    .body(Body::from(r#""ann""#)).unwrap();\nlet created = app.clone().oneshot(request).await.unwrap();\n'
              f'assert_eq!(created.status(), StatusCode::CREATED);\nlet listed = {get("/names")};\n'
              'let value: serde_json::Value = serde_json::from_str(&' + text_of("listed") + ').unwrap();\n'
              'assert_eq!(value, serde_json::json!(["ann"]));',
              after='\n\nasync fn list(State(names): State<Names>) -> Json<Vec<String>> {\n    Json(names.lock().unwrap().clone())\n}\n\n'
                    'pub fn app() -> Router {\n    Router::new().route("/names", post(add_name).get(list)).with_state(Names::default())\n}'),
        stack("header_token_guard", "Welcome the caller when the x-token header is letmein, otherwise answer 401 Unauthorized.",
              'use axum::{http::{HeaderMap, StatusCode}, routing::get, Router};\n',
              "async fn secret(headers: HeaderMap) -> Result<&'static str, StatusCode>",
              '    match headers.get("x-token").and_then(|value| value.to_str().ok()) {\n        Some("letmein") => Ok("welcome"),\n        _ => Err(StatusCode::UNAUTHORIZED),\n    }',
              'let app = app();\nlet request = Request::get("/secret").header("x-token", "letmein").body(Body::empty()).unwrap();\n'
              'let allowed = app.clone().oneshot(request).await.unwrap();\n'
              f'assert_eq!({text_of("allowed")}, "welcome");\nlet denied = {get("/secret")};\nassert_eq!(denied.status(), StatusCode::UNAUTHORIZED);',
              after='\n\npub fn app() -> Router {\n    Router::new().route("/secret", get(secret))\n}'),
        stack("redirect_permanent", "Send old visitors to /new with a permanent redirect.",
              'use axum::{response::Redirect, routing::get, Router};\n',
              "async fn old() -> Redirect", '    Redirect::permanent("/new")',
              f'let app = app();\nlet response = {get("/old")};\nassert_eq!(response.status(), StatusCode::PERMANENT_REDIRECT);\n'
              'assert_eq!(response.headers()["location"], "/new");',
              after='\n\npub fn app() -> Router {\n    Router::new().route("/old", get(old))\n}'),
    ]


def tokio_tasks():
    return [
        stack("spawn_double_sum", "Double every number in its own spawned task and return the sum.",
              "use tokio::task::JoinHandle;\n", "pub async fn sum_in_tasks(numbers: Vec<u64>) -> u64",
              "    let handles: Vec<JoinHandle<u64>> = numbers.into_iter().map(|n| tokio::spawn(async move { n * 2 })).collect();\n"
              "    let mut total = 0;\n    for handle in handles {\n        total += handle.await.unwrap();\n    }\n    total",
              "assert_eq!(sum_in_tasks(vec![1, 2, 3]).await, 12);\nassert_eq!(sum_in_tasks(vec![]).await, 0);"),
        stack("mpsc_squares", "A producer task sends the squares of 1..=limit over an mpsc channel; collect them in order.",
              "use tokio::sync::mpsc;\n", "pub async fn collect_squares(limit: u32) -> Vec<u32>",
              "    let (sender, mut receiver) = mpsc::channel(8);\n    tokio::spawn(async move {\n        for n in 1..=limit {\n"
              "            sender.send(n * n).await.unwrap();\n        }\n    });\n    let mut squares = Vec::new();\n"
              "    while let Some(value) = receiver.recv().await {\n        squares.push(value);\n    }\n    squares",
              "assert_eq!(collect_squares(4).await, vec![1, 4, 9, 16]);\nassert_eq!(collect_squares(0).await, Vec::<u32>::new());"),
        stack("oneshot_reply", "Compute input + 10 in a spawned task and send the result back over a oneshot channel.",
              "use tokio::sync::oneshot;\n", "pub async fn compute_in_task(input: i32) -> i32",
              "    let (sender, receiver) = oneshot::channel();\n    tokio::spawn(async move {\n        let _ = sender.send(input + 10);\n    });\n    receiver.await.unwrap()",
              "assert_eq!(compute_in_task(5).await, 15);\nassert_eq!(compute_in_task(-10).await, 0);"),
        stack("timeout_slow", "Return the slow result, or None if it takes longer than limit_ms milliseconds.",
              "use std::time::Duration;\nuse tokio::time::{sleep, timeout};\n\nasync fn slow() -> u32 {\n    sleep(Duration::from_millis(200)).await;\n    7\n}\n",
              "pub async fn slow_or_none(limit_ms: u64) -> Option<u32>",
              "    timeout(Duration::from_millis(limit_ms), slow()).await.ok()",
              "assert_eq!(slow_or_none(10).await, None);\nassert_eq!(slow_or_none(2000).await, Some(7));"),
        stack("select_fastest", 'Race a 10 ms sleep that yields "fast" against a 200 ms sleep that yields "slow" with tokio::select! and return the winner.',
              "use std::time::Duration;\nuse tokio::time::sleep;\n", "pub async fn first_done() -> &'static str",
              '    tokio::select! {\n        _ = sleep(Duration::from_millis(10)) => "fast",\n        _ = sleep(Duration::from_millis(200)) => "slow",\n    }',
              'assert_eq!(first_done().await, "fast");'),
        stack("mutex_counter", "Spawn that many tasks that each add 1 to a shared tokio Mutex counter; return the final count.",
              "use std::sync::Arc;\nuse tokio::sync::Mutex;\n", "pub async fn count_to(tasks: usize) -> usize",
              "    let counter = Arc::new(Mutex::new(0));\n    let mut handles = Vec::new();\n    for _ in 0..tasks {\n"
              "        let counter = Arc::clone(&counter);\n        handles.push(tokio::spawn(async move {\n            *counter.lock().await += 1;\n"
              "        }));\n    }\n    for handle in handles {\n        handle.await.unwrap();\n    }\n    let total = *counter.lock().await;\n    total",
              "assert_eq!(count_to(25).await, 25);\nassert_eq!(count_to(0).await, 0);"),
        stack("join_both", "Run double(a) and double(b) at the same time with tokio::join!.",
              "use std::time::Duration;\nuse tokio::time::sleep;\n\nasync fn double(n: u32) -> u32 {\n    sleep(Duration::from_millis(5)).await;\n    n * 2\n}\n",
              "pub async fn both(a: u32, b: u32) -> (u32, u32)", "    tokio::join!(double(a), double(b))",
              "assert_eq!(both(2, 5).await, (4, 10));"),
        stack("broadcast_fan_out", "Send value on a broadcast channel with two receivers and return what each receiver got.",
              "use tokio::sync::broadcast;\n", "pub async fn fan_out(value: u32) -> (u32, u32)",
              "    let (sender, mut first) = broadcast::channel(4);\n    let mut second = sender.subscribe();\n    sender.send(value).unwrap();\n"
              "    (first.recv().await.unwrap(), second.recv().await.unwrap())",
              "assert_eq!(fan_out(9).await, (9, 9));"),
        stack("blocking_factorial", "Run the CPU-heavy factorial on tokio's blocking thread pool and return its result.",
              "use tokio::task;\n\nfn heavy(n: u64) -> u64 {\n    (1..=n).product()\n}\n", "pub async fn factorial_blocking(n: u64) -> u64",
              "    task::spawn_blocking(move || heavy(n)).await.unwrap()",
              "assert_eq!(factorial_blocking(5).await, 120);\nassert_eq!(factorial_blocking(0).await, 1);"),
        stack("semaphore_permit", "Acquire a permit, then return how many permits are still available while it is held.",
              "use std::sync::Arc;\nuse tokio::sync::Semaphore;\n", "pub async fn with_permit(semaphore: Arc<Semaphore>) -> usize",
              "    let _permit = semaphore.acquire().await.unwrap();\n    semaphore.available_permits()",
              "let semaphore = Arc::new(Semaphore::new(3));\nassert_eq!(with_permit(semaphore.clone()).await, 2);\nassert_eq!(semaphore.available_permits(), 3);"),
    ]


def serde_error_tasks():
    return [
        stack("serde_camel_case", "A user whose fields are camelCase in JSON (user_name becomes userName).",
              "use serde::{Deserialize, Serialize};\n",
              '#[derive(Debug, PartialEq, Serialize, Deserialize)]\n#[serde(rename_all = "camelCase")]\npub struct User',
              "    pub user_name: String,\n    pub is_admin: bool,",
              'let user = User { user_name: "ann".to_string(), is_admin: true };\nlet json = serde_json::to_string(&user).unwrap();\n'
              'assert_eq!(json, r#"{"userName":"ann","isAdmin":true}"#);\nassert_eq!(serde_json::from_str::<User>(&json).unwrap(), user);'),
        stack("serde_default_skip", "port is 8080 when missing from the JSON, and tags is left out of the JSON when it is empty.",
              "use serde::{Deserialize, Serialize};\n\nfn default_port() -> u16 {\n    8080\n}\n",
              "#[derive(Debug, Serialize, Deserialize)]\npub struct Config",
              '    #[serde(default = "default_port")]\n    pub port: u16,\n    #[serde(default, skip_serializing_if = "Vec::is_empty")]\n    pub tags: Vec<String>,',
              'let config: Config = serde_json::from_str("{}").unwrap();\nassert_eq!(config.port, 8080);\nassert!(config.tags.is_empty());\n'
              'let json = serde_json::to_string(&Config { port: 1, tags: vec![] }).unwrap();\nassert_eq!(json, r#"{"port":1}"#);'),
        stack("serde_tagged_enum", 'An event written as {"type":"created","id":1}: an internal tag named type, with snake_case variant names.',
              "use serde::{Deserialize, Serialize};\n",
              '#[derive(Debug, PartialEq, Serialize, Deserialize)]\n#[serde(tag = "type", rename_all = "snake_case")]\npub enum Event',
              "    Created { id: u32 },\n    Deleted { id: u32 },",
              'let json = serde_json::to_string(&Event::Created { id: 1 }).unwrap();\nassert_eq!(json, r#"{"type":"created","id":1}"#);\n'
              'assert_eq!(serde_json::from_str::<Event>(r#"{"type":"deleted","id":2}"#).unwrap(), Event::Deleted { id: 2 });'),
        stack("thiserror_store_error", 'NotFound(id) prints "item {id} not found", and Io wraps std::io::Error transparently with #[from].',
              "use thiserror::Error;\n", "#[derive(Debug, Error)]\npub enum StoreError",
              '    #[error("item {0} not found")]\n    NotFound(u32),\n    #[error(transparent)]\n    Io(#[from] std::io::Error),',
              'assert_eq!(StoreError::NotFound(3).to_string(), "item 3 not found");\n'
              'let error: StoreError = std::io::Error::new(std::io::ErrorKind::Other, "boom").into();\nassert_eq!(error.to_string(), "boom");'),
        stack("anyhow_parse_port", 'Parse text as a port number; when it fails the error message must start with "invalid port".',
              "use anyhow::{Context, Result};\n", "pub fn parse_port(text: &str) -> Result<u16>",
              '    text.trim().parse::<u16>().with_context(|| format!("invalid port {text:?}"))',
              'assert_eq!(parse_port(" 80 ").unwrap(), 80);\nassert!(parse_port("abc").unwrap_err().to_string().starts_with("invalid port"));\n'
              'assert!(parse_port("70000").is_err());'),
    ]


def all_tasks():
    return axum_tasks() + tokio_tasks() + serde_error_tasks()


def main():
    output = Path(sys.argv[1] if len(sys.argv) > 1 else "data/bench/rust_stack_tasks.jsonl")
    tasks = all_tasks()
    names = [task["name"] for task in tasks]
    assert len(set(names)) == len(names), "task names must be unique"
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as out:
        for task in tasks:
            out.write(json.dumps(task) + "\n")
    print(f"{len(tasks)} stack tasks written to {output}")


if __name__ == "__main__":
    main()
