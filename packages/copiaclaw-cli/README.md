# copiaclaw-cli

CopiaClaw command line client.

First-stage scope:

- remote management through `~/.copiaclaw/config.toml`
- browser login
- API Key import through `--api-key`
- `whoami`, `status`, and `logout`
- `copiaclaw chat` for a temporary local browser chat with streamed Agent output; `/state` reads thread state and `/approve` resumes a pending tool approval
- `copiaclaw agent list` and `copiaclaw agent show <slug>` for inspecting agents visible to the logged-in user
- `copiaclaw kb upload` for knowledge base file uploads
- `copiaclaw agent eval` for running existing Langfuse dataset experiments with a logged-in remote
