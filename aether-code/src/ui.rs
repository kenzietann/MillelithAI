//! Drawing the chat: the transcript, the input box and the status line.

use crate::app::{App, Mode, Role, hard_wrap, word_wrap};
use ratatui::{
    Frame,
    layout::{Constraint, Layout, Position, Rect},
    style::{Color, Modifier, Style, Stylize},
    text::{Line, Span},
    widgets::{Block, Paragraph},
};

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const MAX_INPUT_ROWS: usize = 6;

/// Where the cursor is inside the input box, as (row, column), for a box `width` characters wide.
pub fn cursor_position(app: &App, width: usize) -> (usize, usize) {
    let rows = hard_wrap(&app.input[..app.cursor], width);
    let row = rows.len() - 1;
    let col = rows[row].chars().count();
    if col >= width.max(1) { (row + 1, 0) } else { (row, col) }
}

/// Draws everything and returns how far the transcript can be scrolled (so the caller can keep
/// `app.scroll` from running past the top).
pub fn draw(frame: &mut Frame, app: &App) -> usize {
    let area = frame.area();
    let input_width = area.width.saturating_sub(2) as usize;
    let rows = hard_wrap(&app.input, input_width);
    let (cursor_row, cursor_col) = cursor_position(app, input_width);
    let input_rows = rows.len().max(cursor_row + 1).clamp(1, MAX_INPUT_ROWS);
    let [chat_area, input_area, status_area] = Layout::vertical([
        Constraint::Min(3),
        Constraint::Length(input_rows as u16 + 2),
        Constraint::Length(1),
    ])
    .areas(area);

    let max_scroll = draw_transcript(frame, app, chat_area);

    let title = match app.mode {
        Mode::Chat => " ask Aether ",
        Mode::Code => " code to continue ",
    };
    let top = (cursor_row + 1).saturating_sub(input_rows);
    let visible: Vec<Line> = rows.iter().skip(top).take(input_rows).map(|row| Line::raw(row.clone())).collect();
    frame.render_widget(Paragraph::new(visible).block(Block::bordered().title(title)), input_area);
    frame.set_cursor_position(Position::new(
        input_area.x + 1 + cursor_col as u16,
        input_area.y + 1 + (cursor_row - top) as u16,
    ));

    draw_status(frame, app, status_area);
    max_scroll
}

fn transcript_lines(app: &App, width: usize) -> Vec<Line<'static>> {
    let text_width = width.saturating_sub(2).max(1);
    let mut lines: Vec<Line<'static>> = Vec::new();
    for message in &app.messages {
        let color = match (message.role, message.label.starts_with("completion")) {
            (Role::User, _) => Color::Cyan,
            (Role::Assistant, true) => Color::Yellow,
            (Role::Assistant, false) => Color::Green,
            (Role::Note, _) => Color::DarkGray,
            (Role::Error, _) => Color::Red,
        };
        lines.push(Line::from(Span::styled(
            message.label.clone(),
            Style::new().fg(color).add_modifier(Modifier::BOLD),
        )));
        let mut in_fence = false;
        for row in word_wrap(&message.text, text_width) {
            let fence = row.trim_start().starts_with("```");
            if fence {
                in_fence = !in_fence;
            }
            let style = match message.role {
                Role::Note => Style::new().fg(Color::DarkGray),
                Role::Error => Style::new().fg(Color::Red),
                _ if in_fence || fence || message.label.starts_with("completion") => Style::new().fg(Color::Yellow),
                _ => Style::new(),
            };
            lines.push(Line::styled(format!("  {row}"), style));
        }
        lines.push(Line::raw(""));
    }
    if let Some(pending) = &app.pending {
        let elapsed = pending.started.elapsed();
        let frame = SPINNER[(elapsed.as_millis() / 100) as usize % SPINNER.len()];
        lines.push(Line::styled(
            format!("{frame} Aether is writing… {}s (Esc stops it)", elapsed.as_secs()),
            Style::new().fg(Color::Magenta),
        ));
    }
    lines
}

fn draw_transcript(frame: &mut Frame, app: &App, area: Rect) -> usize {
    let lines = transcript_lines(app, area.width.saturating_sub(2) as usize);
    let height = area.height.saturating_sub(2) as usize;
    let max_scroll = lines.len().saturating_sub(height);
    let scroll = app.scroll.min(max_scroll);
    let end = lines.len() - scroll;
    let start = end.saturating_sub(height);
    let mut block = Block::bordered().title(Line::from(" Aether Code ").bold());
    if scroll > 0 {
        block = block.title(Line::from(format!(" ↑ {scroll} lines up (PageDown for the end) ")).right_aligned());
    }
    frame.render_widget(Paragraph::new(lines[start..end].to_vec()).block(block), area);
    max_scroll
}

fn draw_status(frame: &mut Frame, app: &App, area: Rect) {
    let settings = app.settings();
    let (dot, color) = match app.server_online {
        Some(true) => ("● online", Color::Green),
        Some(false) => ("● offline", Color::Red),
        None => ("● checking", Color::DarkGray),
    };
    let path = match (&app.mode, &app.path) {
        (Mode::Code, Some(p)) => format!(" │ file {p}"),
        (Mode::Code, None) => " │ file auto".to_string(),
        _ => String::new(),
    };
    let dim = Style::new().fg(Color::DarkGray);
    let line = Line::from(vec![
        Span::styled(format!(" {} ", app.mode.name().to_uppercase()), Style::new().fg(Color::Black).bg(Color::Cyan)),
        Span::raw(format!(" temp {} │ max {}{path} │ ", settings.temperature, settings.max_tokens)),
        Span::styled(dot, Style::new().fg(color)),
        Span::styled(format!(" {}", app.server), dim),
        Span::styled("  Tab mode · Ctrl+J newline · /help", dim),
    ]);
    frame.render_widget(Paragraph::new(line), area);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::Completion;
    use ratatui::{Terminal, backend::TestBackend};

    fn screen(app: &App, width: u16, height: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal.draw(|frame| {
            draw(frame, app);
        })
        .unwrap();
        let buffer = terminal.backend().buffer().clone();
        (0..height)
            .map(|y| (0..width).map(|x| buffer[(x, y)].symbol().to_string()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn the_screen_shows_the_conversation_the_input_and_the_status() {
        let mut app = App::new("http://127.0.0.1:8089");
        app.insert_str("what is a Vec?");
        let text = screen(&app, 80, 16);
        assert!(text.contains("Aether Code"), "{text}");
        assert!(text.contains("is a base model"), "the welcome note: {text}");
        assert!(text.contains("what is a Vec?"), "the input: {text}");
        assert!(text.contains("CHAT") && text.contains("temp 0.5") && text.contains("checking"), "{text}");
    }

    #[test]
    fn answers_and_errors_appear_and_the_server_dot_follows_the_state() {
        let mut app = App::new("s");
        app.insert_str("hi");
        let crate::app::Action::Send(id, _) = app.submit() else { panic!() };
        assert!(screen(&app, 80, 16).contains("Aether is writing"));
        app.finish(id, Ok(Completion { text: "Hello there".into(), finish_reason: "stop".into(), tokens: 2 }));
        let text = screen(&app, 80, 16);
        assert!(text.contains("you") && text.contains("Hello there") && text.contains("online"), "{text}");
        app.insert_str("again");
        let crate::app::Action::Send(id, _) = app.submit() else { panic!() };
        app.finish(id, Err("cannot reach the server".into()));
        let text = screen(&app, 80, 20);
        assert!(text.contains("cannot reach the server") && text.contains("offline"), "{text}");
    }

    #[test]
    fn a_long_transcript_scrolls_and_reports_how_far() {
        let mut app = App::new("s");
        for i in 0..30 {
            app.note(&format!("line number {i}"));
        }
        let mut terminal = Terminal::new(TestBackend::new(60, 12)).unwrap();
        let mut max = 0;
        terminal.draw(|frame| max = draw(frame, &app)).unwrap();
        assert!(max > 50, "{max}");
        let bottom = screen(&app, 60, 12);
        assert!(bottom.contains("line number 29") && !bottom.contains("line number 3\n"), "{bottom}");
        app.scroll_up(1000);
        let top = screen(&app, 60, 12);
        assert!(top.contains("lines up") && !top.contains("line number 29"), "{top}");
    }

    #[test]
    fn the_cursor_sits_after_the_typed_text_even_after_a_wrap() {
        let mut app = App::new("s");
        app.insert_str("abcdef");
        assert_eq!(cursor_position(&app, 4), (1, 2));
        app.insert_str("gh");
        assert_eq!(cursor_position(&app, 4), (2, 0), "a full row moves the cursor down");
        app.clear_input();
        app.insert_str("ab\n");
        assert_eq!(cursor_position(&app, 10), (1, 0));
    }

    #[test]
    fn code_mode_shows_the_file_setting() {
        let mut app = App::new("s");
        app.toggle_mode();
        assert!(screen(&app, 90, 12).contains("file auto"));
    }
}
