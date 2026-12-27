# copiaclaw-cli

Command line client for [CopiaClaw](https://github.com/jerry1993-tech/CopiaClaw), providing remote management, authentication, temporary local browser chat, agent inspection and evaluation, and knowledge base upload and search.

## Requirements

- Python 3.12 or 3.13 (`>=3.12,<3.14`)
- A CopiaClaw server 1.0.0 or newer that advertises the required CLI capabilities in `/api/system/discovery`

## Installation

```bash
pip install copiaclaw-cli
```

or with uv:

```bash
uv tool install copiaclaw-cli
```

Verify the installation:

```bash
copiaclaw --version
```

## Quick start

The default remote is `local` at `http://localhost:5173`. Add and select your server first:

```bash
copiaclaw remote add my-server http://localhost:5173
copiaclaw remote use my-server
```

Log in with the browser device-code flow or an existing API Key (`yxkey_...`):

```bash
copiaclaw login --browser
# or
copiaclaw login --api-key yxkey_your_api_key
```

Check the connection and authentication state:

```bash
copiaclaw whoami
copiaclaw status
```

Configuration is stored in `~/.copiaclaw/config.toml` with owner-only permissions (0600). API Keys are stored in that file, so do not commit or share it.

## Commands

### Remote and authentication

```text
copiaclaw remote add <name> <url>
copiaclaw remote use <name>
copiaclaw remote list
copiaclaw remote ping [name]
copiaclaw login [--remote <name>] [--browser | --api-key <key>] [--no-open]
copiaclaw whoami [--remote <name>]
copiaclaw status [--remote <name>]
copiaclaw logout [--remote <name>] [--local-only]
```

`copiaclaw login` uses browser device-code login by default and prompts interactively when neither `--browser` nor `--api-key` is provided. `--api-key` validates the `yxkey_` prefix and checks the key against the remote. `logout --local-only` clears local credentials without revoking the API Key on the server.

### Chat

```text
copiaclaw chat [--remote <name>] [--agent-slug <slug>] [--no-open]
```

Starts a temporary local browser chat on `127.0.0.1` that streams Agent output; `--agent-slug` defaults to `default-chatbot`. Inside the chat, send `/state` to read the current thread state, or `/approve` to approve the latest pending tool approval. Stop the server with `Ctrl+C`. The command requires a logged-in remote.

### Agents

```text
copiaclaw agent list [--remote <name>] [--json]
copiaclaw agent show <slug> [--remote <name>] [--json]
copiaclaw agent eval --dataset-name <name> --agent-slug <slug>
    [--experiment-name <name>] [--remote <name>]
    [--max-concurrency <n>] [--timeout-seconds <seconds>]
```

`agent list` and `agent show` inspect agents visible to the logged-in user.

`agent eval` runs an existing Langfuse dataset as a Langfuse experiment against a logged-in remote. It requires:

- `LANGFUSE_PUBLIC_KEY`
- `LANGFUSE_SECRET_KEY`
- Optional `LANGFUSE_BASE_URL`
- Dataset items whose `input` is a string or an object containing a string in `input`, `query`, `question`, or `prompt` (the extracted query must not be empty)

### Knowledge bases

```text
copiaclaw kb list [--remote <name>] [--json]
copiaclaw kb files --kb-id <id> [--query <text>] [--offset <n>] [--limit <n>]
    [--status <status>] [--remote <name>] [--json]
copiaclaw kb query --kb-id <id> <query> [--file-name <text>] [--top-k <n>]
    [--search-mode <mode>] [--remote <name>] [--json]
copiaclaw kb open --kb-id <id> --file-id <id> [--offset <n>] [--limit <n>]
    [--remote <name>] [--json]
copiaclaw kb find --kb-id <id> --file-id <id> --pattern <pattern> [-p <pattern> ...]
    [--regex] [--case-sensitive] [--max-windows <n>] [--window-size <n>]
    [--remote <name>] [--json]
```

`kb list`, `kb files`, `kb query`, `kb open`, and `kb find` are read-only commands that operate on knowledge bases visible to the logged-in user.

```text
copiaclaw kb upload <path> [--kb-id <id>] [--remote <name>] [--yes]
    [--concurrency <n>] [--include-ext <exts>] [--exclude-ext <exts>]
    [--force-upload-file]
```

`kb upload` uploads a file or directory to a knowledge base. It requires an admin account with manage permission on the target knowledge base. By default only `.docx`, `.html`, `.htm`, `.md`, and `.txt` files are selected; `--include-ext` replaces the default allowlist and `--exclude-ext` removes extensions from it. Each file must be 100 MB or smaller and `--concurrency` is between 1 and 300 (default 10). `--yes` skips extension selection and upload confirmation, but pass `--kb-id` in non-interactive environments when multiple uploadable knowledge bases exist.

Business commands (`login`, `whoami`, `status`, `logout`, `chat`, `agent`, and `kb`) accept `--remote <name>` to select a configured remote. The read-only agent and knowledge base query commands accept `--json` to print the raw API response.

## Configuration

The configuration file uses the following layout:

```toml
current = "local"

[remotes.local]
url = "http://localhost:5173"
api_key = "yxkey_..."
api_key_id = "..."

[remotes.my-server]
url = "https://copiaclaw.example.com"
api_key = ""
api_key_id = ""
```

Changing a remote URL clears its stored API Key.

## License

MIT. See [LICENSE](LICENSE).
