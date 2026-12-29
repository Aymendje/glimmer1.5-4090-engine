//! Text extraction from Office documents (`.docx`, `.xlsx`, `.pptx`), HTML and plain text.
//!
//! Uses a character-level tag stripper rather than an XML parser: no DTDs, no external entities and no
//! network access. Archives are read in memory, with limits on the number and size of their parts.
//! Only text is extracted: macros are never run, and files are not scanned for malware.

use anyhow::{bail, ensure, Context, Result};
use std::io::{Cursor, Read};
use zip::ZipArchive;

const MAX_ENTRY_BYTES: usize = 16 * 1024 * 1024;
const MAX_TOTAL_BYTES: usize = 32 * 1024 * 1024;
const MAX_ENTRIES: usize = 10_000;
/// Cells further right than this are appended without padding.
const MAX_PADDED_COLUMNS: usize = 1024;

struct OfficeArchive<'a> {
    zip: ZipArchive<Cursor<&'a [u8]>>,
    read_so_far: usize,
}

impl<'a> OfficeArchive<'a> {
    fn open(bytes: &'a [u8]) -> Result<Self> {
        let zip = ZipArchive::new(Cursor::new(bytes)).context("invalid or damaged Office document")?;
        ensure!(zip.len() <= MAX_ENTRIES, "invalid Office document: more than {MAX_ENTRIES} parts");
        Ok(Self { zip, read_so_far: 0 })
    }

    fn has(&self, name: &str) -> bool {
        self.zip.index_for_name(name).is_some()
    }

    /// Parts named `<prefix><number>.xml`, in numeric order.
    fn numbered(&self, prefix: &str) -> Vec<String> {
        let mut parts: Vec<(u32, String)> = self
            .zip
            .file_names()
            .filter_map(|n| {
                let n = n.ok()?;
                Some((n.strip_prefix(prefix)?.strip_suffix(".xml")?.parse().ok()?, n.to_string()))
            })
            .collect();
        parts.sort();
        parts.into_iter().map(|(_, n)| n).collect()
    }

    fn read(&mut self, name: &str) -> Result<String> {
        let part = match self.zip.by_name(name) {
            Ok(p) => p,
            Err(zip::result::ZipError::UnsupportedArchive(why)) => {
                bail!("unsupported Office document (password-protected?): {why}")
            }
            Err(e) => return Err(e).with_context(|| format!("invalid Office document: cannot read {name}")),
        };
        let mut buf = Vec::new();
        // The declared size can lie, so limit what is actually decompressed.
        part.take(MAX_ENTRY_BYTES as u64 + 1)
            .read_to_end(&mut buf)
            .with_context(|| format!("invalid Office document: {name} is damaged"))?;
        self.read_so_far += buf.len();
        ensure!(
            buf.len() <= MAX_ENTRY_BYTES && self.read_so_far <= MAX_TOTAL_BYTES,
            "Office document exceeds the size limit after decompression"
        );
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }
}

/// Decode `&amp;`-style and numeric references, each exactly once.
fn decode_xml_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp..];
        // The longest reference to a character is `&#x10FFFF;`.
        let end = rest.bytes().take(12).position(|b| b == b';');
        let decoded = end.and_then(|end| {
            let name = &rest[1..end];
            match name {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some('\u{a0}'),
                _ => {
                    let digits = name.strip_prefix('#')?;
                    let code = match digits.strip_prefix(['x', 'X']) {
                        Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                        None => digits.parse().ok()?,
                    };
                    char::from_u32(code).filter(|&c| c != '\0')
                }
            }
        });
        match (decoded, end) {
            (Some(c), Some(end)) => {
                out.push(c);
                rest = &rest[end + 1..];
            }
            _ => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Remove tags, turning `block_tags` into line breaks and `tab_tags` into tabs. Closing tags are
/// written with their slash (`/w:p`); self-closing ones without it (`w:br`).
fn strip_tags(xml: &str, block_tags: &[&str], tab_tags: &[&str], skip_content_of: &[&str]) -> String {
    let mut out = String::with_capacity(xml.len() / 2);
    let mut rest = xml;
    loop {
        let Some(open) = rest.find('<') else {
            out.push_str(&decode_xml_entities(rest));
            break;
        };
        out.push_str(&decode_xml_entities(&rest[..open]));
        rest = &rest[open + 1..];
        if let Some(comment) = rest.strip_prefix("!--") {
            rest = comment.split_once("-->").map_or("", |(_, after)| after);
            continue;
        }
        if let Some(text) = rest.strip_prefix("![CDATA[") {
            let (text, after) = text.split_once("]]>").unwrap_or((text, ""));
            out.push_str(text);
            rest = after;
            continue;
        }
        let Some((tag, after)) = rest.split_once('>') else { break };
        rest = after;
        let name = tag.split_whitespace().next().unwrap_or("").trim_end_matches('/');
        let is = |list: &[&str]| list.iter().any(|t| name.eq_ignore_ascii_case(t));
        if is(block_tags) {
            if !out.ends_with('\n') {
                out.push('\n');
            }
        } else if is(tab_tags) {
            out.push('\t');
        } else if is(skip_content_of) && !tag.ends_with('/') {
            let mut from = 0;
            rest = loop {
                let Some(at) = rest[from..].find("</").map(|at| from + at) else { break "" };
                let (tag, end) = rest.as_bytes()[at + 2..].split_at_checked(name.len()).unwrap_or_default();
                let ends = end.first().is_none_or(|b| b.is_ascii_whitespace() || matches!(b, b'>' | b'/'));
                if ends && tag.eq_ignore_ascii_case(name.as_bytes()) {
                    break &rest[at..];
                }
                from = at + 2;
            };
        }
    }
    out.trim().to_string()
}

/// Next `<name ...>...</name>` or `<name .../>` in `xml`, as `(attributes, content, rest)`.
/// Doesn't confuse `<c>` with `<cols>`.
fn next_element<'a>(xml: &'a str, name: &str) -> Option<(&'a str, &'a str, &'a str)> {
    let open = format!("<{name}");
    let mut from = 0;
    loop {
        let start = from + xml[from..].find(&open)? + open.len();
        from = start;
        if !xml[start..].starts_with([' ', '>', '/', '\t', '\r', '\n']) {
            continue;
        }
        let tag_end = start + xml[start..].find('>')?;
        let rest = &xml[tag_end + 1..];
        if let Some(attrs) = xml[start..tag_end].strip_suffix('/') {
            return Some((attrs, "", rest));
        }
        let (content, rest) = rest.split_once(&format!("</{name}>"))?;
        return Some((&xml[start..tag_end], content, rest));
    }
}

fn elements<'a>(xml: &'a str, name: &'static str) -> impl Iterator<Item = (&'a str, &'a str)> {
    let mut rest = xml;
    std::iter::from_fn(move || {
        let (attrs, content, after) = next_element(rest, name)?;
        rest = after;
        Some((attrs, content))
    })
}

fn attribute<'a>(attrs: &'a str, name: &str) -> Option<&'a str> {
    let mut from = 0;
    loop {
        let start = from + attrs[from..].find(name)?;
        from = start + name.len();
        let value = attrs[from..].trim_start().strip_prefix('=').map(str::trim_start);
        if let Some(value) = value.filter(|_| attrs[..start].ends_with(|c: char| c.is_ascii_whitespace())) {
            let quote = value.chars().next().filter(|q| matches!(q, '"' | '\''))?;
            return value[1..].split(quote).next();
        }
    }
}

/// The part without its namespace prefix, if its root has one: some programs write `<x:row>` for `<row>`.
fn without_prefix(xml: String, root: &str) -> String {
    let prefixed = |at: usize| {
        let start = xml[..at].rfind('<')? + 1;
        let prefix = &xml[start..at];
        prefix.ends_with(':').then_some(prefix).filter(|p| p[..p.len() - 1].bytes().all(|b| b.is_ascii_alphanumeric()))
    };
    let Some(prefix) = xml.find(&format!(":{root}")).and_then(|at| prefixed(at + 1)) else { return xml };
    xml.replace(&format!("<{prefix}"), "<").replace(&format!("</{prefix}"), "</")
}

/// Zero-based column of a cell reference such as `C7`.
fn column_index(cell_ref: &str) -> Option<usize> {
    let letters = cell_ref.bytes().take_while(u8::is_ascii_uppercase);
    let n = letters.take(4).fold(0usize, |n, b| n * 26 + usize::from(b - b'A') + 1);
    n.checked_sub(1)
}

fn sheet_text(xml: &str, shared: &[String]) -> String {
    let mut rows = Vec::new();
    for (_, row) in elements(xml, "row") {
        let mut cells: Vec<String> = Vec::new();
        for (attrs, body) in elements(row, "c") {
            // Empty cells are often left out of the file; keep the others in their column.
            if let Some(col) = attribute(attrs, "r").and_then(column_index).filter(|&c| c < MAX_PADDED_COLUMNS) {
                while cells.len() < col {
                    cells.push(String::new());
                }
            }
            let value = || next_element(body, "v").map_or("", |(_, v, _)| v.trim());
            let text = match attribute(attrs, "t") {
                Some("inlineStr") => strip_tags(body, &[], &[], &[]),
                Some("s") => value().parse().ok().and_then(|i: usize| shared.get(i)).cloned().unwrap_or_default(),
                Some("b") => (if value() == "1" { "TRUE" } else { "FALSE" }).to_string(),
                _ => decode_xml_entities(value()),
            };
            cells.push(text.replace(['\n', '\t'], " "));
        }
        while cells.last().is_some_and(String::is_empty) {
            cells.pop();
        }
        if !cells.is_empty() {
            rows.push(cells.join("\t"));
        }
    }
    rows.join("\n")
}

/// Extract readable text from an Office document, or decode plain text, CSV, Markdown, JSON or HTML.
pub fn extract_office_document_text(bytes: &[u8], hint: &str) -> Result<String> {
    ensure!(
        !bytes.starts_with(b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1"),
        "unsupported Office document: it is password-protected, or in the old format of .doc, .xls and .ppt"
    );
    if !bytes.starts_with(b"PK\x03\x04") {
        let office = [".docx", ".xlsx", ".pptx", "wordprocessingml", "spreadsheetml", "presentationml"];
        // Some programs give a table in plain text or HTML such a name. That can still be read.
        ensure!(
            !bytes.contains(&0) || !office.iter().any(|kind| hint.to_lowercase().contains(kind)),
            "invalid Office document: the file is damaged"
        );
        let raw = String::from_utf8_lossy(bytes).into_owned();
        if hint.to_lowercase().contains("html") {
            let blocks = ["/p", "/div", "/tr", "/li", "br", "/h1", "/h2", "/h3", "/h4", "/h5", "/h6"];
            return Ok(strip_tags(&raw, &blocks, &["/td", "/th"], &["script", "style"]));
        }
        return Ok(raw);
    }

    let mut doc = OfficeArchive::open(bytes)?;
    if doc.has("word/document.xml") {
        let xml = doc.read("word/document.xml")?;
        return Ok(strip_tags(&xml, &["/w:p", "/w:tr", "w:br"], &["w:tab", "/w:tc"], &[]));
    }
    let numbered_sections = |parts: Vec<String>, label: &str| -> String {
        let texts = parts.into_iter().enumerate().filter(|(_, t)| !t.is_empty());
        texts.map(|(i, t)| format!("[{label} {}]\n{t}", i + 1)).collect::<Vec<_>>().join("\n\n")
    };
    let sheets = doc.numbered("xl/worksheets/sheet");
    if !sheets.is_empty() {
        let shared: Vec<String> = if doc.has("xl/sharedStrings.xml") {
            // An empty `<si/>` still takes up an index.
            elements(&without_prefix(doc.read("xl/sharedStrings.xml")?, "sst"), "si").map(|(_, si)| strip_tags(si, &[], &[], &[])).collect()
        } else {
            Vec::new()
        };
        let texts =
            sheets.iter().map(|s| Ok(sheet_text(&without_prefix(doc.read(s)?, "worksheet"), &shared))).collect::<Result<Vec<_>>>()?;
        return Ok(numbered_sections(texts, "Sheet"));
    }
    let slides = doc.numbered("ppt/slides/slide");
    if !slides.is_empty() {
        let texts = slides
            .iter()
            .map(|s| Ok(strip_tags(&doc.read(s)?, &["/a:p", "/a:tr", "a:br"], &["/a:tc"], &[])))
            .collect::<Result<Vec<_>>>()?;
        return Ok(numbered_sections(texts, "Slide"));
    }
    bail!("unsupported ZIP archive (expected .docx, .xlsx, or .pptx)")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use zip::write::SimpleFileOptions;

    fn archive(parts: &[(&str, &str)]) -> Vec<u8> {
        let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (name, text) in parts {
            w.start_file(*name, SimpleFileOptions::default()).unwrap();
            w.write_all(text.as_bytes()).unwrap();
        }
        w.finish().unwrap().into_inner()
    }

    #[test]
    fn word_documents() {
        let doc = archive(&[
            ("[Content_Types].xml", "<Types/>"),
            (
                "word/document.xml",
                "<w:document><w:p><w:pPr/><w:r><w:t>Caf&#233; &amp;lt; &lt;b&gt;</w:t></w:r></w:p>\
                 <w:p><w:r><w:t>a</w:t><w:tab/><w:t>b</w:t><w:br w:type=\"page\"/><w:t>c</w:t></w:r></w:p></w:document>",
            ),
        ]);
        assert_eq!(extract_office_document_text(&doc, "x.docx").unwrap(), "Café &lt; <b>\na\tb\nc");
    }

    #[test]
    fn spreadsheets_keep_strings_and_columns_aligned() {
        let doc = archive(&[
            ("xl/sharedStrings.xml", "<sst><si><t>zero</t></si><si/><si><r><t>t</t></r><r><t>wo</t></r></si></sst>"),
            (
                "xl/worksheets/sheet1.xml",
                "<worksheet><cols><col min=\"1\"/></cols><sheetData><row r=\"1\"><c r=\"A1\" t=\"s\"><v>0</v></c>\
                 <c r=\"C1\" t=\"s\"><v>2</v></c><c r=\"D1\"/></row><row r=\"2\"><c r=\"B2\"><v>4.5</v></c>\
                 <c r=\"C2\" t=\"b\"><v>1</v></c></row></sheetData></worksheet>",
            ),
            ("xl/worksheets/sheet10.xml", "<row><c t=\"inlineStr\"><is><t>ten</t></is></c></row>"),
            ("xl/worksheets/sheet2.xml", "<row><c><v>2</v></c></row>"),
        ]);
        assert_eq!(
            extract_office_document_text(&doc, "x.xlsx").unwrap(),
            "[Sheet 1]\nzero\t\ttwo\n\t4.5\tTRUE\n\n[Sheet 2]\n2\n\n[Sheet 3]\nten"
        );
    }

    #[test]
    fn presentations_and_html() {
        let doc = archive(&[
            ("ppt/slides/slide2.xml", "<a:p><a:t>two</a:t></a:p>"),
            ("ppt/slides/slide1.xml", "<a:p><a:t>one</a:t></a:p><a:p><a:t>more</a:t></a:p>"),
        ]);
        assert_eq!(extract_office_document_text(&doc, "").unwrap(), "[Slide 1]\none\nmore\n\n[Slide 2]\ntwo");
        let html = b"<style>p { x }</style><P class=a>One</P><!-- <p>no</p> --><script>1 < 2</script>Two";
        assert_eq!(extract_office_document_text(html, "text/html").unwrap(), "One\nTwo");
        assert_eq!(extract_office_document_text(b"a,b\n<1>", "x.csv").unwrap(), "a,b\n<1>");
    }

    #[test]
    fn protected_and_damaged_documents_are_refused() {
        let old = b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1\0\x01rest";
        for name in ["x.docx", "x.txt", ""] {
            let err = extract_office_document_text(old, name).unwrap_err().to_string();
            assert!(err.contains("unsupported") && err.contains("password"), "{name}: {err}");
        }
        for name in ["x.docx", "X.XLSX", "application/vnd.openxmlformats-officedocument.presentationml.presentation"] {
            let err = extract_office_document_text(b"\0\x01\x02garbage", name).unwrap_err().to_string();
            assert!(err.contains("invalid Office document"), "{name}: {err}");
        }
        // A table in plain text under the wrong name, and text in another encoding.
        assert_eq!(extract_office_document_text(b"a;b", "x.xlsx").unwrap(), "a;b");
        assert!(extract_office_document_text(b"a\0b\0", "x.txt").is_ok());
    }

    #[test]
    fn spreadsheets_of_other_programs() {
        let strings = ("xl/sharedStrings.xml", "<?xml version='1.0'?><x:sst xmlns:x='u'><x:si><x:t>zero</x:t></x:si></x:sst>");
        let sheet = "<?xml version='1.0'?><x:worksheet xmlns:x='u'><x:cols><x:col/></x:cols><x:sheetData><x:row r='1'>\
                     <x:c\tr='B1' s='1' t='s'><x:v>0</x:v></x:c><x:c r = \"C1\"><x:v>5</x:v></x:c></x:row></x:sheetData></x:worksheet>";
        let text = |parts: &[(&str, &str)]| extract_office_document_text(&archive(parts), "x.xlsx").unwrap();
        assert_eq!(text(&[strings, ("xl/worksheets/sheet1.xml", sheet)]), "[Sheet 1]\n\tzero\t5");
        let plain = sheet.replace("<x:", "<").replace("</x:", "</");
        assert_eq!(text(&[strings, ("xl/worksheets/sheet1.xml", &plain)]), "[Sheet 1]\n\tzero\t5");
        assert_eq!(attribute(" xr=\"1\" r='a\"b' s=\"it's\"", "r"), Some("a\"b"));
        assert_eq!((attribute(" xr=\"1\"", "r"), attribute(" s=\"it's\"", "s"), attribute(" r=1", "r")), (None, Some("it's"), None));
    }

    #[test]
    fn literal_text_and_similar_tag_names() {
        let text = |html: &[u8]| extract_office_document_text(html, "x.html").unwrap();
        assert_eq!(text(b"a<![CDATA[<b> &amp; c]]>d"), "a<b> &amp; cd");
        assert_eq!(text(b"<script>1</scripted>2</script >seen"), "seen");
        assert_eq!(text(b"<script>1</script"), "");
    }

    #[test]
    fn many_script_tags_take_linear_time() {
        let html = "<script>x</SCRIPT>a".repeat(200_000);
        let t = std::time::Instant::now();
        assert_eq!(extract_office_document_text(html.as_bytes(), "x.html").unwrap().len(), 200_000);
        assert!(t.elapsed().as_secs() < 5, "took {:?}", t.elapsed()); // it was about 10 s per 200,000
    }

    #[test]
    fn hostile_archives_are_refused() {
        let bomb = "0".repeat(MAX_ENTRY_BYTES + 1);
        let err = extract_office_document_text(&archive(&[("word/document.xml", &bomb)]), "").unwrap_err();
        assert!(err.to_string().contains("size limit"), "{err}");
        let half = "0".repeat(MAX_ENTRY_BYTES - 1);
        let sheets = [
            ("xl/worksheets/sheet1.xml", half.as_str()),
            ("xl/worksheets/sheet2.xml", half.as_str()),
            ("xl/worksheets/sheet3.xml", half.as_str()),
        ];
        assert!(extract_office_document_text(&archive(&sheets), "").is_err());
        assert!(extract_office_document_text(&archive(&[("readme.txt", "x")]), "x.docx").is_err());
        let mut cut = archive(&[("word/document.xml", "<w:p>text</w:p>")]);
        cut.truncate(cut.len() / 2);
        assert!(extract_office_document_text(&cut, "").is_err());
    }
}
