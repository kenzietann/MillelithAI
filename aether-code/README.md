# Millelith Aether 2 chat

A terminal chat for the Millelith Aether 2 model (489M parameters, TypeScript / Angular / NestJS / Rust),
built with [Ratatui](https://ratatui.rs). It is a client: the model runs in the local server from the
model bundle (`~/code/millelith/ai/dist/aether-code-bundle`), this program only sends text and shows
what comes back.

## Run it

Two terminals:

```bash
./serve.sh            # 1. the model server (leave it running; ./serve.sh small uses the 4-bit model)
cargo run --release   # 2. the chat
```

Use another server with `--server http://host:8089` or `AETHER_SERVER`. For a single answer without
the screen: `aether-code --once "your question"` (add `--code` to continue code instead).

## Two modes (Tab switches)

- **chat**: wraps your question in a markdown transcript with two short example answers, so the base
  model replies in turn. The model was never trained to chat, so answers are often vague or wrong.
- **code**: continues the code you type. A comment that says what the code should do, then the
  function line, works best. The answer stops where the block you opened is closed. This is where the
  model is strongest: short, common code.

## Keys and commands

| | |
|---|---|
| Enter | send |
| Shift+Enter, Ctrl+J, Alt+Enter | new line (Shift+Enter needs a terminal with the kitty keyboard protocol: Ghostty, kitty, WezTerm, iTerm2, Alacritty, foot; elsewhere use Ctrl+J) |
| Tab | switch mode |
| PageUp / PageDown | scroll |
| Esc | stop the answer that is being written |
| Ctrl+Y | put the last code prompt and its completion back in the input, to keep going |
| Ctrl+L, Ctrl+U | clear the chat, clear the input |
| Ctrl+C | stop the answer, or quit when idle |

If a key does not do what you expect, `aether-code --keys` shows what your terminal sends for it.

`/mode chat|code`, `/temp 0.3`, `/tokens 128`, `/path src/main.rs` (or `/path auto`: the server
guesses TypeScript, Rust, HTML ... from the code), `/clear`, `/help`, `/quit`.

## Limits

- The model is small and often wrong about facts and logic. Check what it writes.
- It has a 2048-token window: the chat keeps only the latest turns.
- Wide characters (Japanese, emoji) can shift the cursor, the input box counts characters.
- Answers arrive whole, not word by word: the server does not stream yet.

## Develop

```bash
cargo test    # 23 tests: prompts, commands, editing, the HTTP client against a fake server, the screen
```

`src/app.rs` is the chat logic, `src/ui.rs` the drawing, `src/client.rs` the HTTP client.
