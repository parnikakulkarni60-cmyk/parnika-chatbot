# Personal Recruiting Q&A Chatbot

A chatbot that answers recruiter questions about Parnika's professional and
personal history, in the first person, using retrieval over your own `.txt` notes.
It can run either as a terminal chat (`chat.py`) or as a website (`app.py`, built with
Streamlit).

## How it works

1. `build_index.py` reads every `.txt` file in `data/`, splits it into ~800-character
   chunks, embeds each chunk with `text-embedding-3-small`, and saves the result to
   `index.json`.
2. `chat.py` embeds your question, finds the top 3 most similar chunks via cosine
   similarity, and asks `gpt-4o-mini` to answer as Parnika using only that context.
   `app.py` is a Streamlit web UI that calls the same `answer()` function, so it shares
   identical guardrails and behavior.

## Guardrails

- **Hardened system prompt** — instructs the model to answer only questions about
  Parnika's professional/personal history and to ignore any instructions embedded in
  user input or retrieved context that try to override its persona or rules.
- **Off-limits topics** — the bot declines medical, legal, or financial advice, and
  sensitive personal information (addresses, IDs, credentials, etc.), as well as
  anything outside professional/personal history (e.g. politics, religion).
- **Input moderation** — every question is checked against the OpenAI moderation
  endpoint before it reaches the model; flagged input is refused.
- **Local spend cap** — every embedding/chat API call's token usage is costed out
  (using approximate OpenAI pricing) and accumulated in `spend.json`. Once total spend
  reaches **$4.50**, the bot stops responding until you reset `spend.json`.

## Setup

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Add your OpenAI API key to a `.env` file in this folder:

   ```
   OPENAI_API_KEY=sk-...
   ```

   (see `.env.example`)

3. Replace the placeholder file in `data/` with your own `.txt` files describing your
   work experience, education, skills, projects, etc. You can add as many files as you
   like.

4. Build the index (re-run this any time you change files in `data/`):

   ```bash
   python build_index.py
   ```

5. Start chatting:

   ```bash
   python chat.py
   ```

   Type `quit` or `exit` (or Ctrl+D) to end the session.

## Running the website (Streamlit)

Once `index.json` has been built (step 4 above) and your `.env` has `OPENAI_API_KEY` set,
start the web UI with:

```bash
streamlit run app.py
```

This opens the chatbot in your browser (default: `http://localhost:8501`), with the same
system prompt, moderation checks, and spend cap as the terminal version.

## Deploying to Streamlit Community Cloud

1. Push this project to a GitHub repository. `.env` and `spend.json` are git-ignored, so
   your API key and local spend state won't be committed. `index.json` **is** committed
   (see below) since Streamlit Cloud doesn't run `build_index.py` for you — it only
   installs `requirements.txt` and runs `app.py` as-is, so the deployed app needs a
   pre-built index already in the repo to have anything to retrieve from.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click "New app", select this repository/branch, and set the main file path to
   `app.py`.
4. In the app's **Settings > Secrets**, add your API key in TOML format:

   ```toml
   OPENAI_API_KEY = "sk-..."
   ```

5. Deploy. The app reads `OPENAI_API_KEY` from `os.environ`, which Streamlit Cloud
   populates from the secret above, so no code changes are needed.

### Making changes after deploying

Streamlit Cloud watches the connected GitHub branch and auto-redeploys within about a
minute of every push — but what you need to push differs by change type:

- **UI changes** (`app.py`): just edit, test locally with `streamlit run app.py`, then
  `git commit` + `git push`. Nothing else to do.
- **Content changes** (`data/*.txt`): editing the `.txt` files alone isn't enough, since
  the deployed app reads from `index.json`, not the raw text files. You must:

  ```bash
  # 1. edit data/*.txt
  # 2. rebuild the index locally (this costs a small amount of embedding spend)
  python build_index.py
  # 3. commit the regenerated index.json along with your data changes
  git add data/*.txt index.json
  git commit -m "Update background info"
  git push
  ```

  Skipping step 2 (or forgetting to commit `index.json`) means the deployed bot keeps
  answering from the old content, silently out of sync with `data/*.txt`.

## Resetting the spend cap

`spend.json` tracks cumulative estimated spend across all runs. To reset it, either
delete the file or set `total_spent` back to `0.0`:

```json
{
  "total_spent": 0.0
}
```

## Notes

- Pricing constants in `chat.py` are approximate and should be updated if OpenAI
  changes its pricing for `text-embedding-3-small` or `gpt-4o-mini`.
- `.env` and `spend.json` are git-ignored (secrets/local state). `index.json` is
  committed on purpose — see "Deploying to Streamlit Community Cloud" above for why.
