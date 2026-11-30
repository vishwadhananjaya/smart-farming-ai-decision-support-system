
# Predictive AI-Based Decision Support System for Smart Farming Entrepreneurship

## Project Overview

This project presents an AI-based decision support system designed to help farmers in Sri Lanka make informed agricultural decisions.

The system combines Machine Learning, market price forecasting, and financial analysis to recommend suitable crops based on predicted agricultural performance, expected profitability, available budget, and associated risks.

## Problem Statement

Agricultural entrepreneurs often face uncertainty when selecting crops due to variations in crop yields, market prices, cultivation costs, and environmental conditions.

The system addresses these challenges by providing data-driven predictions and financial insights to support crop planning and investment decisions.

## Project Objectives

- Predict crop yields using Machine Learning.
- Forecast agricultural market prices.
- Recommend crops using predicted performance and financial indicators.
- Estimate revenue, profit, return on investment, and break-even prices.
- Identify potential financial and production risks.
- Support scenario-based decision-making.

## Key Features

### Crop Recommendation
Recommends crops based on predicted yield, expected profitability, budget feasibility, and risk factors.

### Crop Yield Prediction
Uses a Random Forest regression model to estimate crop yield based on crop type, district, cultivation season, soil characteristics, and expected weather conditions.

### Market Price Forecasting
Uses crop-specific forecasting models, including ARIMA and SARIMA approaches, to estimate future agricultural market prices.

### Profitability Analysis
Calculates expected revenue, cultivation costs, profit, return on investment, and break-even prices.

### Risk Assessment
Provides risk indicators based on historical data coverage, variability, and financial uncertainty.

### What-If Scenario Analysis
Allows users to explore how changes in cultivation area, budget, and other inputs affect predicted financial outcomes.

### Explainable AI
Provides explanations to help users interpret Machine Learning predictions and recommendations.

## Technology Stack

**Programming and Machine Learning**
- Python
- Scikit-learn
- Pandas
- NumPy
- Statsmodels

**Backend**
- FastAPI
- REST APIs

**Frontend**
- Next.js
- JavaScript

**Database**
- Microsoft SQL Server

**Development Tools**
- Visual Studio Code
- Jupyter Notebook
- GitHub

## Machine Learning Models

### Yield Prediction
- Model: Random Forest Regressor
- Target: Crop yield (kg/ha)
- Inputs: Crop, district, season, soil and expected weather features

### Price Forecasting
- Approaches: Crop-specific time-series forecasting
- Models explored: ARIMA, SARIMA and other forecasting baselines
- Output: Predicted market price (LKR/kg)

## System Architecture

The application uses a frontend-backend architecture.

1. Users enter agricultural and financial information through the Next.js interface.
2. The frontend sends requests to the FastAPI backend.
3. The backend processes inputs and runs the relevant prediction models.
4. Business calculations combine yield, price, and cultivation costs.
5. The application returns crop recommendations, financial indicators, risk information, and explanations.

## Model Evaluation

Machine Learning models were evaluated using appropriate regression metrics, including:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

## Future Improvements

- Expand the available crop and historical datasets.
- Improve forecast accuracy using additional data sources.
- Enhance model deployment and monitoring.
- Expand scenario analysis and decision-support capabilities.

## Project Status

Final-year academic project developed as part of Data Science studies.

## Developer

**Vishwa Dhananjeya**

Aspiring Machine Learning Engineer

[LinkedIn](https://www.linkedin.com/in/vishwa-dhananjaya-ml)
