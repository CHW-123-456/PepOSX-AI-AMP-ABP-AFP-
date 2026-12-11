# PepOSX-AI: AMP (ABP/AFP): An explainable deep learning framework incorporating CNN and Transformer for antibacterial and antifungal peptide prediction (v1.0)
PepOSX-AI: AMP (ABP/AFP) utilizes a deep learning framework to predict cell-penetrating peptides (CPPs). It integrates Transformer and CNN models for feature extraction, achieving high AUC values and enhanced interpretability.
# Overview
This repository contains the model source code, model training dataset, and independent external datasets. It provides resources for model training, evaluation, and solutions for predicting the activity of novel antibacterial and antifungal peptides using the model.
# Features
Model source code for ABP/AFP prediction Datasets for training and evaluation Protocols for predicting the activity of new peptides
# Web Server
You can access the PepOSX-AI: AMP (ABP/AFP) web server to predict ABP/AFP activity at: www.peposx.com
# Usage
1. Model Training: Use the source code to train the models with your datasets.
2. Evaluation: Evaluate the performance of the models using the provided datasets and protocols.
3. Prediction: Follow the protocols to predict the activity of new peptides using the PepOSX-AI: AMP (ABP/AFP) models.
#  Directory Structure
dataset/: Contains datasets for training and evaluation.
src/: Source code files for model training.
#  Datasets
Table S1.Dataset for model training: Datasets for training and evaluation.
Table S2. Dataset for model application: Independent datasets for evaluation.
# src/
PepOSX-AI： AFP/ABP v1.0.py: Source code files for model training.
# How to use it
# Preparing Your Data
1. Save your peptide sequences in an XLSX file named CPP.xlsx.
2. Ensure the file contains a column named sequence with your peptide sequences.
3. Ensure that the column next to the peptide sequences in the file contains the column name "Bioactivity", so that the model can recognize the activity of the peptides.
# Feature selection
1. View the available physicochemical features in the "ALL_FEATURES" section of the code.
2. Select the polypeptide physicochemical features that the model needs to learn in the "physicochemical_features" section of the code.
#  Run code
Permalink: Run code
The code can be run on VS Code.
Note:
• Prediction: 1 for ABP/AFP and 0 for Non-ABP/AFP. Other related files can be found in PepOSX-Al：AFP/ABP v1.0.rar.
