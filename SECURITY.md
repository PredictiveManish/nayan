# Security

Nayan is a local tool. It reads model files from your disk, and it can hold
cloud API keys. That combination is why the server is locked to the machine it
runs on.

## How the local server is protected

| risk | what stops it |
|---|---|
| another website calling the API | **no CORS**. The dashboard is served from the same origin, so no other origin is granted access, and preflights are not answered. |
| DNS rebinding (a hostile domain resolving to 127.0.0.1) | **Host-header allowlist**. Requests whose `Host` is not `localhost`, `127.0.0.1` or `[::1]` get a 421. Add more with `NAYAN_ALLOWED_HOSTS`. |
| a page you visit driving this one (CSRF) | **Per-session token**. Generated at startup, injected into the served page, and required as `X-Nayan-Token` on every `/api/*` call. It changes every time the server starts. |
| a key being sent somewhere hostile | **Provider validation**. `base_url` must be plain http(s) with no embedded credentials, `api_key_env` must look like an environment variable name, and an existing provider cannot be re-pointed at a new URL without being removed first. |
| reading arbitrary local files | **Path allowlist**. Model paths must sit under your home directory, the working directory, the scan folders, the HF cache or the Ollama store. Override with `NAYAN_ALLOWED_PATHS`. |
| model output injecting markup | every model-derived string that reaches `innerHTML` is escaped, quotes included. `tests/test_frontend_safety.py` fails the build on any unescaped interpolation, on `insertAdjacentHTML`/`outerHTML`/`document.write`, and on a `fetch` that forgets the token. |

## What is not protected

- **Anyone with access to your machine.** The token is in the page source; it
  stops other *origins*, not another local user.
- **A token in a URL.** The token is only read from the `X-Nayan-Token` header,
  never from the query string, so it cannot leak into browser history or logs.
- **`--host 0.0.0.0`.** That exposes the port to your network. The token still
  applies, but you are now serving a tool that reads your disk. Don't, unless you
  know why you want it.
- **A malicious model file.** The GGUF reader parses a binary format; a crafted
  file could crash the process. It runs as you, with your permissions.

## Reporting

Open an issue, or if it is sensitive, use GitHub's private vulnerability
reporting on the repository.
