# Security Policy

## Report a vulnerability

Please don't open a public issue. Use **Report a vulnerability** on this repository's **Security** tab. Include the version, the request or file that triggers the problem, and what happens.

Only the latest version gets security fixes.

## Before you expose the server

- **There is no API key by default**, and the server listens on every network interface. Set `GLIMMER_API_KEY`, or make sure only trusted machines can reach it.
- **There is no TLS and no rate limiting.** Put a reverse proxy in front for both.
- **Attachments are parsed by FFmpeg and Poppler** inside the container, as an unprivileged user, with time and size limits. They are not scanned for malware.
- **Media URLs that lead to private addresses are refused.** `GLIMMER_ALLOW_PRIVATE_MEDIA_URLS=1` turns that protection off.

The [README](README.md#security--operational-defaults) has the full list of defaults.
