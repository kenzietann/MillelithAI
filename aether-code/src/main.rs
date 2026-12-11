//! Aether Code chat: a terminal chat for the Aether Code model, built with Ratatui.
//!
//! It talks to the local proxy that runs the model (see README.md), so start that first.

mod app;
mod client;
mod ui;

use app::{Action, App, DEFAULT_SERVER};
use client::{Client, Completion};
use ratatui::DefaultTerminal;
use ratatui::crossterm::{
    event::{
        self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyEventKind, KeyboardEnhancementFlags,
        PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
    },
    execute,
    terminal::supports_keyboard_enhancement,
};
use std::{io, sync::mpsc, thread, time::Duration};

enum Msg {
    Done(u64, Result<Completion, String>),
    Health(bool),
}

const USAGE: &str = "aether-code [--server URL] [--once TEXT [--code]]\n\n  --server URL   where the model's proxy listens (default http://127.0.0.1:8089, or $AETHER_SERVER)\n  --once TEXT    no screen: send TEXT, print the answer and exit (--code continues it as code;\n                 <|cursor|> inside TEXT marks the gap to fill)";

fn main() -> io::Result<()> {
    let mut server = std::env::var("AETHER_SERVER").unwrap_or_else(|_| DEFAULT_SERVER.to_string());
    let mut once: Option<String> = None;
    let mut code = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--once" => match args.next() {
                Some(text) => once = Some(text),
                None => return Err(io::Error::other("--once needs some text")),
            },
            "--code" => code = true,
            "--keys" => return show_keys(),
            "--server" => match args.next() {
                Some(url) => server = url,
                None => return Err(io::Error::other("--server needs a URL")),
            },
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => return Err(io::Error::other(format!("unknown option {other}\n\n{USAGE}"))),
        }
    }

    if let Some(text) = once {
        return run_once(&server, &text, code);
    }

    let mut terminal = ratatui::init();
    let _ = execute!(io::stdout(), EnableBracketedPaste);
    // Most terminals send the same bytes for Enter and Shift+Enter. Terminals that speak the kitty
    // keyboard protocol (Ghostty, kitty, WezTerm, iTerm2, Alacritty, foot ...) tell them apart once asked,
    // so Shift+Enter can insert a new line. Others keep Ctrl+J and Alt+Enter.
    // The request is sent without asking first: a terminal that does not know it ignores it.
    let _ = execute!(
        io::stdout(),
        PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
    );
    let result = run(&mut terminal, &server);
    let _ = execute!(io::stdout(), PopKeyboardEnhancementFlags);
    let _ = execute!(io::stdout(), DisableBracketedPaste);
    ratatui::restore();
    result
}

/// `aether-code --keys`: shows what the terminal sends for each key, to debug keys like Shift+Enter.
fn show_keys() -> io::Result<()> {
    ratatui::crossterm::terminal::enable_raw_mode()?;
    println!("asks for the kitty keyboard protocol: {:?}\r", supports_keyboard_enhancement());
    let _ = execute!(
        io::stdout(),
        PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
    );
    println!("press keys (Shift+Enter, Enter ...), q quits\r");
    loop {
        if let Event::Key(key) = event::read()? {
            println!("{:?} {:?} {:?}\r", key.code, key.modifiers, key.kind);
            if key.code == ratatui::crossterm::event::KeyCode::Char('q') {
                break;
            }
        }
    }
    let _ = execute!(io::stdout(), PopKeyboardEnhancementFlags);
    ratatui::crossterm::terminal::disable_raw_mode()
}

/// The same path as the chat screen (prompt, request, answer), without the screen.
fn run_once(server: &str, text: &str, code: bool) -> io::Result<()> {
    let client = Client::new(server);
    let mut app = App::new(client.base());
    if code {
        app.toggle_mode();
    }
    // "<|cursor|>" marks where the cursor is, for filling a gap in the middle of the code
    match text.split_once("<|cursor|>") {
        Some((before, after)) => {
            app.insert_str(before);
            let cursor = app.cursor;
            app.insert_str(after);
            app.cursor = cursor;
        }
        None => app.insert_str(text),
    }
    let Action::Send(id, request) = app.submit() else {
        return Err(io::Error::other("nothing to send"));
    };
    app.finish(id, client.complete(&request));
    let last = app.messages.last().expect("there is always a message");
    println!("{}", last.text);
    if last.role == app::Role::Error {
        return Err(io::Error::other("the model did not answer"));
    }
    Ok(())
}

fn check_server(client: &Client, tx: &mpsc::Sender<Msg>) {
    let (client, tx) = (client.clone(), tx.clone());
    thread::spawn(move || {
        let _ = tx.send(Msg::Health(client.healthy()));
    });
}

fn run(terminal: &mut DefaultTerminal, server: &str) -> io::Result<()> {
    let client = Client::new(server);
    let mut app = App::new(client.base());
    let (tx, rx) = mpsc::channel::<Msg>();
    check_server(&client, &tx);

    while !app.quit {
        let mut max_scroll = 0;
        terminal.draw(|frame| max_scroll = ui::draw(frame, &app))?;
        app.scroll = app.scroll.min(max_scroll);

        while let Ok(message) = rx.try_recv() {
            match message {
                Msg::Done(id, result) => app.finish(id, result),
                Msg::Health(online) => {
                    if !online && app.server_online.is_none() {
                        app.note(&format!(
                            "cannot reach the model server at {}. Start it in another terminal with ./serve.sh, then just send a message.",
                            app.server
                        ));
                    }
                    app.server_online = Some(online);
                }
            }
        }

        if event::poll(Duration::from_millis(100))? {
            match event::read()? {
                Event::Key(key) if key.kind == KeyEventKind::Press => {
                    if let Action::Send(id, request) = app.on_key(key) {
                        let (client, tx) = (client.clone(), tx.clone());
                        thread::spawn(move || {
                            let _ = tx.send(Msg::Done(id, client.complete(&request)));
                        });
                    }
                }
                Event::Paste(text) => app.insert_str(&text),
                _ => {}
            }
        }
    }
    Ok(())
}
