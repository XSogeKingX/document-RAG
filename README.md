# Multi Doc Agent

A Streamlit application that allows you to create multiple, persistent AI-powered chat agents, each an expert on a specific PDF document you provide. Chat with your documents and get answers with verifiable sources cited directly from the text.



## ✨ Features

- **Multi-Agent Architecture**: Create distinct chat agents for different PDF documents.
- **Persistent Memory**: Agents are saved locally and automatically reloaded when you restart the application.
- **Simple Agent Management**: Easily create, select, and delete agents through the sidebar UI.
- **Interactive Chat Interface**: A clean and intuitive chat window for interacting with your chosen agent.
- **Verifiable Answers**: Each response from the AI includes an expandable section to view the exact text chunks from the PDF used to generate the answer.
- **Chat History Control**: Clear the conversation history for any agent with a single click.

---

## 🛠️ Tech Stack

- **Framework**: Streamlit
- **LLM**: Google Gemini (`gemini-1.5-flash`) via `google-generativeai`
- **Vector Database**: ChromaDB (Persistent Client)
- **Embedding Model**: `SentenceTransformer` (`all-MiniLM-L6-v2`)
- **Text Processing**: LangChain (`RecursiveCharacterTextSplitter`), PyMuPDF (`fitz`)

---

## 🚀 Getting Started

Follow these instructions to set up and run the project on your local machine.

### Prerequisites

- Python 3.8 or higher
- A Google API Key. You can get one from [Google AI Studio](https://aistudio.google.com/app/apikey).

### 1. Clone the Repository

Clone the project to your local machine:
```bash
git clone <clone_url>
cd <file_path>
