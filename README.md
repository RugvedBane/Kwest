<p align="center">
  <img src="assets/Kwest-logo.svg" alt="Kwest Logo" width="200">
</p>

<h1 align="center">Kwest</h1>

<p align="center">
  An AI-powered agent for automating Kaggle competition workflows.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/LangChain-1C3C3C" alt="LangChain">
  <img src="https://img.shields.io/badge/LangGraph-1C3C3C" alt="LangGraph">
  <img src="https://img.shields.io/badge/LLM-DeepSeek-167D57" alt="DeepSeek">
  <img src="https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Platform-Kaggle-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle">
</p>

---

## Overview

Kwest is a tool-using AI agent that automates key stages of the Kaggle competition workflow, from inspecting datasets and generating machine learning code to executing training on Kaggle kernels, submitting predictions, and tracking experiments.

Built with Python, LangChain, LangGraph, and DeepSeek V4.1 Flash 1017, Kwest provides a conversational interface for managing competition experiments without repeatedly handling the same setup and execution steps manually.

## Kwest in Action

A walkthrough of Kwest's competition workflow, from data inspection and feature analysis to model execution and experiment review.

> *Note: The recording is sped up at selected points to keep the walkthrough concise.*

<div align="center">
  <video src="https://github.com/user-attachments/assets/464cfac4-ed70-4637-8f1c-7896dc4c20aa" controls width="100%"></video>
</div>

## Why I Built Kwest

I built Kwest myself, from scratch, because I kept repeating the same loop on every Kaggle competition: inspect the data, write the code, run it, wait for it to finish, read the logs, submit, and note the score somewhere. None of these steps is hard, but repeating them slows down the part that matters, which is deciding what to try next.

Kwest started as a tool for my own competitions, so it is built around how I work. It is not a hosted product, but you can clone it, add your own Kaggle token and LLM key. See [Installation](#installation) and use it on your own competitions. Setup takes a few terminal commands, and after that you work through the Streamlit chat interface.

It is built for people who already do Kaggle tabular competitions and want to spend less time on setup and execution. Kwest does not come up with modeling ideas for you. You bring the ideas, and Kwest writes, runs and tracks the experiments to test them. See [Limitations](#limitations) for what to expect.

## Key Features

Iterating on Kaggle competitions involves repeatedly inspecting datasets, writing training scripts, launching kernels, checking execution results, and submitting predictions.

Kwest brings these operations into a single agent-driven workflow.

- **Automated execution:** Generates training code and runs it on Kaggle kernels.
- **Tool-based interaction:** Uses dedicated tools for dataset inspection, feature analysis, competition information, execution, and submission.
- **Experiment tracking:** Maintains persistent records of experiment descriptions, scores, and observations.
- **Competition isolation:** Maintains separate Kaggle kernels and solution files for each competition.
- **Conversational interface:** Allows users to manage competition workflows through natural-language instructions.
- **Human oversight:** Keeps the user involved in reviewing generated code, evaluating results, and deciding what to experiment with next.

## Architecture

Kwest follows a tool-calling agent architecture. The LLM interprets user requests, selects the appropriate tools, and uses their results to formulate responses. All Kaggle operations go through the Kaggle CLI, and kernel outputs are downloaded locally before submission.

<p align="center">
  <img src="assets/Kwest-architecture.svg" alt="Kwest architecture diagram" width="640">
</p>

### Core Components

#### 1. Agent and Reasoning Layer

- Built using LangChain and LangGraph's `create_react_agent`.
- Uses DeepSeek V4.1 Flash 1017 as the LLM.
- Interprets natural-language requests and selects tools based on their descriptions and system instructions.
- Uses controlled tool execution to avoid unnecessary parallel calls and repeated kernel submissions.
- Maintains a limited conversation history to provide context across interactions.

#### 2. Tool Layer

Implemented in `agent_tools.py`, these tools provide access to Kaggle competition operations and local experiment data.

| Tool | Responsibility |
|---|---|
| `inspect_competition_data` | Downloads and profiles competition datasets, including shapes, data types, and missing values. |
| `analyze_feature_importance` | Performs LightGBM-based feature analysis using gain importance, correlation, mutual information, and categorical target rates. It also screens candidate features and recommends the ones that beat a noise-based gate. |
| `get_competition_info_tool` | Retrieves competition metadata and related information. |
| `get_leaderboard_tool` | Fetches competition leaderboard information. |
| `get_submissions_tool` | Retrieves submission history and scores. |
| `get_current_solution` | Reads the existing solution before modifying it. |
| `run_on_kaggle` | Writes the training script, pushes a Kaggle kernel, monitors execution, and retrieves output logs. Runs on CPU by default, with an opt-in GPU mode. |
| `submit_to_competition` | Submits the generated prediction file to the competition. |

#### 3. Kaggle Execution Layer

- Uses the Kaggle CLI through Python's `subprocess` module.
- Generates and pushes Python training scripts as Kaggle kernels.
- Monitors kernel execution and retrieves relevant logs.
- Returns the tail of the log when a kernel fails, so the agent can read the actual traceback.
- Maintains a separate kernel for each competition, with dynamically generated kernel identifiers.
- Stores competition-specific solution files and kernel metadata locally.
- Downloads the generated `submission.csv` locally before submission.

#### 4. Experiment Memory

Implemented through `memory.py` and `experiments.json`.

- Stores experiment descriptions, scores, and notes.
- Maintains experiment history across sessions.
- Provides relevant experiment context to the agent.
- Allows users to log results directly through chat.

Example command:

```text
log: LightGBM with interaction features | 0.94706 | Improved public leaderboard score
```

#### 5. Streamlit Frontend

The Streamlit interface provides a centralized workspace for interacting with Kwest.

- **Chat:** Conversational interface for requesting competition operations.
- **Kwest's Code:** Displays generated solution code and kernel information.
- **Experiments:** Displays logged experiments, scores, and observations.
- **Settings:** Manages the selected competition.
- **About:** Provides project and workflow information.

The interface uses a custom green visual theme aligned with Kwest's branding.

## Typical Workflow

1. **Configure a competition:** Enter a Kaggle competition slug in Settings.
2. **Inspect the data:** Ask Kwest to download and analyze the competition dataset.
3. **Analyze features:** Use feature importance analysis to identify potentially useful predictors.
4. **Generate and execute code:** Ask Kwest to develop a model. The agent generates a training script, pushes it to a Kaggle kernel, and monitors execution.
5. **Review results:** Inspect the generated solution, kernel status, and execution logs.
6. **Submit predictions:** Ask Kwest to submit the generated `submission.csv`.
7. **Track experiments:** Log important runs and compare results over time.

## Installation

**You need:**

- Python 3.11
- A phone-verified Kaggle account and its legacy API key (`kaggle.json`)
- A Rapid Router API key

### Quick start (Windows)

```powershell
git clone https://github.com/RugvedBane/Kwest.git
cd Kwest
.\run.bat
```

On the first run, Kwest creates a virtual environment and installs the required dependencies. This may take a few minutes. Notepad then opens a `.env` file. Fill in your keys, save it and close Notepad:

```text
RAPIDROUTER_API_KEY=your_rapid_router_key
KAGGLE_USERNAME=your_kaggle_username
KAGGLE_KEY=your_kaggle_api_key
```

Your Kaggle username and key are inside `kaggle.json`. Kwest then opens in your browser. Next time, just run `.\run.bat`.

<details>
<summary><b>macOS / Linux</b></summary>

```bash
git clone https://github.com/RugvedBane/Kwest.git
cd Kwest
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env   # then add your keys
streamlit run streamlit_app.py
```

</details>

### Before using a competition

Accept its rules on kaggle.com, then enter its slug in **Settings**.

### Notes

- For the terminal chat, activate the virtual environment and run `python Kwest.py`.
- Kwest runs on CPU by default. See [GPU and CPU Execution](#gpu-and-cpu-execution).
- Never commit .env, kaggle.json, or .streamlit/secrets.toml. These files contain credentials and are excluded through .gitignore.

## GPU and CPU Execution

Kwest runs Kaggle kernels on **CPU by default**. GPU is opt-in: it is only used when you explicitly ask for it (for example, "train this on GPU").

Kaggle's free GPU kernels (T4) are not always available. A GPU run can sit in the "Queued" state and never start. When this happens, Kwest reports the stall after about 150 seconds and stops. It does not retry on its own. You can cancel the session on kaggle.com and ask Kwest to rerun on CPU.

Use CPU for tabular models such as LightGBM, XGBoost, and CatBoost. These train quickly on CPU for typical competition datasets. Use GPU only when training neural networks, where it makes a real difference.

## Telemetry

Kwest sends basic usage events to PostHog (app start, kernel run, submission, and whether they succeeded) with a random install ID. Your code, prompts, API keys and Kaggle username are never sent.

It is on by default. Set `KWEST_TELEMETRY=0` in `.env` to turn it off.

## Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Agent Framework | LangChain, LangGraph |
| LLM | DeepSeek V4.1 Flash 1017 |
| Tool Execution | LangChain Tools, Python subprocess |
| Kaggle Integration | Kaggle CLI |
| Local Analysis | LightGBM, scikit-learn, Pandas, NumPy |
| Generated Solutions (run on Kaggle) | LightGBM, XGBoost, CatBoost |
| Frontend | Streamlit |
| Experiment Storage | JSON |
| Configuration | python-dotenv |

## Project Structure

```text
Kwest/
│
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions workflow
│
├── .streamlit/
│   └── config.toml             # Streamlit configuration
│
├── assets/
│   ├── Kwest-architecture.svg  # System architecture diagram
│   └── Kwest-logo.svg          # Project logo
│
├── comp_data/
│   └── <competition-slug>/    # Downloaded competition data (git-ignored)
│
├── solutions/
│   └── <competition-slug>/
│       ├── solution.py         # Competition training script
│       ├── kernel-metadata.json  # Generated kernel metadata (git-ignored)
│       └── output/             # Generated kernel outputs (git-ignored)
│
├── tests/
│   ├── test_agent_tools.py     # Agent tools tests
│   └── test_memory.py          # Memory tests
│
├── .env.example                # Environment variables template
├── .gitignore
├── Kwest.py                    # Agent construction and system instructions
├── Kwest_logo.svg              # Project logo
├── LICENSE                     # Project license
├── README.md
├── agent_tools.py              # Kaggle and ML tools
├── experiments.json            # Persistent experiment history
├── main.py                     # Kaggle CLI operations
├── memory.py                   # Experiment memory management
├── pyproject.toml              # Ruff configuration
├── requirements.txt
├── run.bat                     # Setup and launch script
└── streamlit_app.py            # Streamlit frontend
```

## Engineering Decisions

A few implementation decisions were made to improve reliability and keep the architecture manageable.

- **Dedicated competition kernels:** Each competition gets its own kernel instead of sharing one across unrelated competitions.
- **On-demand competition context:** Competition metadata, leaderboard information, and submission history are retrieved through tools rather than loading everything into the agent's initial context.
- **Controlled tool execution:** Parallel tool calls are disabled to reduce conflicting or duplicated execution requests.
- **Bounded history:** Conversation history is limited, and failed kernel runs return only the tail of the log so the agent can read the traceback without growing the context.
- **Error handling:** The agent is instructed to report execution failures and timeouts rather than automatically retrying kernel runs.
- **CPU by default:** GPU kernels are opt-in because Kaggle's GPU queue is unreliable, and the agent reports which accelerator actually ran.
- **Existing solution awareness:** The agent can retrieve the current solution before making modifications.
- **Persistent experiment tracking:** Experiment history is stored locally and remains available across sessions.

## Testing

Kwest currently includes **63 unit tests** covering its core functionality and critical execution paths.

The test suite focuses on:

- **Agent tools:** Target detection, dataset inspection, feature importance analysis, competition selection, and submission handling.
- **Data processing:** Target preparation, feature generation, and dataset validation.
- **Model utilities:** Regression, binary classification, multiclass classification, and scoring logic.
- **Error handling:** Missing files, invalid inputs, malformed CSVs, and unexpected failures.
- **Kaggle integration:** Credential validation and submission CLI interactions, tested using mocks to avoid real submissions.

Tests use `pytest`, temporary directories, and mocked external operations to keep execution isolated and reproducible.

Run the complete test suite:

```bash
python -m pytest tests/ -v
```

**Testing is still ongoing.** The current test suite does not cover every function or execution path in Kwest. Additional tests will be added over time to improve coverage and reliability.

## Status

Kwest is in active development. The full competition workflow works end to end and has been validated on a real competition, but it has had limited real-world use so far. Generated code and kernel results should always be reviewed before submitting.

### End-to-End Validation

Kwest completed the following workflow on the Kaggle Playground Series S6E11 competition:

`Dataset Inspection → Feature Analysis → Model Training → Prediction Generation → Kaggle Submission`

| Approach | Public Score |
|---|---:|
| Previous manual approach | 0.94579 |
| Kwest-assisted approach | 0.94765 |

Final private score: 0.94397 (top 61%). The private score was lower than the public score, and the final rank dropped 11 places from the public leaderboard.

This run validates the pipeline end to end. The improvement over the manual baseline is on the public score only, and the final private result was lower. It is a single-competition result, not a claim of consistent leaderboard performance across competitions.

## Limitations

Kwest is an early version. These are the main things to know before relying on it:

- **Human-guided by design.** Kwest runs, monitors and iterates on solutions under your direction. It does not find new modeling ideas on its own, so results depend heavily on the guidance you give it.
- **Limited real-world validation.** The full workflow has been tested end to end on a small number of competitions. Results across many competitions have not been established yet.
- **Tabular competitions only.** The tools, including the feature importance analysis, assume a `train.csv` and `test.csv` setup. Image, text and other competition types are untested.
- **Short conversation memory.** Chat history is truncated to the most recent messages. Experiments are saved to `experiments.json`, but Kwest has no long-term memory of past conversations.
- **No outside knowledge of the competition.** Kwest does not read public notebooks or discussions. Its ideas come from the LLM and from you.
- **No automatic retries.** On a failed or timed-out run, Kwest reports the error and stops, and it runs one tool call per request. It does not loop on its own. For GPU stalls, see [GPU and CPU Execution](#gpu-and-cpu-execution).
- **Local use only.** Kwest is not deployed anywhere. Hosting it on Streamlit Community Cloud would wipe saved experiments and solutions, because its filesystem is temporary. A real database is needed first.
- **Pinned Kaggle CLI.** Kwest uses `kaggle==1.6.17`. Newer versions of the CLI have not been tested.
- **Review before submitting.** Generated code can contain bugs. Kwest never submits on its own, so check results before you submit.

## License

This project is licensed under the [MIT License](LICENSE).
