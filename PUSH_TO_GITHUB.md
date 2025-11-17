# Instructions to Push to GitHub

## Step 1: Create a GitHub Repository

1. Go to https://github.com/new
2. Repository name: `langchain-rag-qa-system` (or any name you prefer)
3. Description: "A Retrieval-Augmented Generation (RAG) pipeline built with LangChain for question-answering over a custom knowledge base"
4. Set to **Public**
5. **DO NOT** initialize with README, .gitignore, or license (we already have these)
6. Click "Create repository"

## Step 2: Push to GitHub

After creating the repository, run these commands:

```bash
cd /Users/palakkothari/Desktop/assignmnet

# Add the remote (replace YOUR_USERNAME with your GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/langchain-rag-qa-system.git

# Push to GitHub
git branch -M main
git push -u origin main
```

## Alternative: Using SSH (if you have SSH keys set up)

```bash
git remote add origin git@github.com:YOUR_USERNAME/langchain-rag-qa-system.git
git branch -M main
git push -u origin main
```

## Quick One-Liner (after creating repo on GitHub)

Replace `YOUR_USERNAME` and `REPO_NAME` with your details:

```bash
git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git && git branch -M main && git push -u origin main
```

