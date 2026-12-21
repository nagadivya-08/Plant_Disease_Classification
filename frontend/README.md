# Frontend — Plant Disease Detection and Severity Grading

This folder contains the initial directory structure for the **React.js** web application that will serve as the user interface for the Plant Disease Detection and Severity Grading system.

## Planned Purpose

The frontend will communicate with the FastAPI backend to support:
1. Plant disease detection and classification outputs.
2. Leaf and disease-region segmentation visualizations and four-grade (`0`, `1`, `2`, `3`) severity grading results.
3. Explainable AI (XAI) visual outputs.
4. Out-of-domain / confidence-related evaluation displays where exposed by the API.

## Directory Structure

```text
frontend/
├── public/        # Static public assets
├── src/
│   ├── assets/    # Images, icons, and static media
│   ├── components/# Reusable UI components
│   ├── pages/     # Route/page-level views
│   ├── services/  # API client modules for the FastAPI backend
│   ├── styles/    # Stylesheets and design tokens
│   └── App.jsx    # Root application component (placeholder)
├── package.json   # Project metadata (no packages installed yet)
└── README.md
```

## Status

Folder structure only. No packages are installed and no UI components are implemented yet.
