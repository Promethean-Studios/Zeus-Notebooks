# Zeus Notebook

**An extended Jupyter environment by Promethean Studios.**

<img width="125" height="54" alt="Screenshot 2026-12-23 2 24 26 AM" src="https://github.com/user-attachments/assets/77f146f9-0424-4e06-a6c1-c0b30f6b2bc1" />


Zeus is a customizable notebook environment built on top of Jupyter, with additional tools and integrations for machine learning development, model experimentation, training monitoring, and the Promethean ecosystem.

Zeus combines the flexibility of Jupyter with a dedicated interface for working with models, datasets, training workflows, and Dynamic Data Management (DDM).

## Features

- **Jupyter Integration:** Interactive Python notebooks and kernel execution.
- **Model Development:** Work with PyTorch, Hugging Face Transformers, and other ML frameworks.
- **DDM Controls:** Access and experiment with Promethean's Dynamic Data Management technology.
- **Training Monitoring:** View training metrics and monitor model development.
- **GPU Workflows:** Support GPU-powered machine learning workflows when compatible hardware and drivers are available.
- **Model Flexibility:** Designed to support different models and inference backends.
- **Custom Interface:** Additional Promethean-specific tools and interface components.

## Installation

### 1. Download Zeus

Download the latest Zeus ZIP archive from the repository.

Alternatively, clone the repository:

```bash
git clone https://github.com/Promethean-Studios/zeus.git
```

### 2. Upload the ZIP (GitHub Codespaces)

If using GitHub Codespaces:

1. Open your Codespace.
2. Open the Explorer sidebar.
3. Navigate to your desired installation directory.
4. Upload `zeus.zip`.

### 3. Extract the ZIP

Open the terminal and run:

```bash
unzip zeus.zip -d zeus
```

If `unzip` is unavailable:

```bash
sudo apt update
sudo apt install unzip -y
```

### 4. Enter the Zeus Directory

```bash
cd zeus
```

Inspect the project files:

```bash
ls -la
```

### 5. Install Dependencies

If the project contains a `requirements.txt` file:

```bash
pip install -r requirements.txt
```

For a cleaner installation, create a virtual environment first:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 6. Launch Zeus

Follow the startup instructions provided by the project.

For a standard Jupyter installation, the command is:

```bash
jupyter lab
```

If Zeus includes its own server entry point, use the project's designated startup command instead.

## Hardware

Zeus is designed to work across different hardware configurations.

- **CPU:** Suitable for notebook development and lightweight workloads.
- **NVIDIA GPU:** Enables accelerated training and inference with compatible CUDA-enabled frameworks.
- **Memory:** Requirements depend on the models, datasets, and workloads being used.

GPU acceleration requires compatible hardware, drivers, CUDA support, and framework installations.

## Promethean Ecosystem

Zeus is part of the Promethean Studios ecosystem.

It is designed to complement projects such as:

- **Talos:** Promethean's open-source language model family.
- **TalosDDM:** Dynamic Data Management for efficient KV-cache management.
- **Argo:** A larger model development and training initiative within the Talos family.

Zeus is intended to provide a unified workspace for experimenting with and developing these technologies.

## Project Philosophy

Zeus builds on established notebook infrastructure rather than attempting to reinvent it.

Its purpose is to extend the existing Jupyter experience with tools and integrations that make machine learning development more accessible, organized, and efficient.

The goal is to remain flexible, modular, and compatible with the broader Python machine learning ecosystem.

## License

See the repository's `LICENSE` file for licensing terms.

---

**Zeus Notebook**

Developed by **Promethean Studios**.
