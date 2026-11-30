import warnings

import numpy as np

import pandas as pd

from statsmodels.tsa.statespace.sarimax import SARIMAX



def prepare_xgb_price_features(data):

    prepared_data = (
        data.copy()
        .sort_values(["Crop", "Date"])
        .reset_index(drop=True)
    )

    for lag in [1, 2, 3, 6, 12]:

        prepared_data[f"Lag_{lag}"] = (
            prepared_data.groupby("Crop")[
                price_target_column
            ].shift(lag)
        )

    for window in [3, 6, 12]:

        prepared_data[f"Rolling_Mean_{window}"] = (
            prepared_data.groupby("Crop")[
                price_target_column
            ].transform(
                lambda x: x.shift(1)
                .rolling(window=window)
                .mean()
            )
        )

        prepared_data[f"Rolling_Std_{window}"] = (
            prepared_data.groupby("Crop")[
                price_target_column
            ].transform(
                lambda x: x.shift(1)
                .rolling(window=window)
                .std(ddof=1)
            )
        )

    prepared_data["Month_Sin"] = np.sin(
        2 * np.pi * prepared_data["Month"] / 12
    )

    prepared_data["Month_Cos"] = np.cos(
        2 * np.pi * prepared_data["Month"] / 12
    )

    return (
        prepared_data.dropna(
            subset=price_feature_columns
            + [price_target_column]
        )
        .reset_index(drop=True)
    )



def recursive_xgb_price_forecast(
    model,
    crop,
    historical_prices,
    forecast_steps=12
):

    history = (
        historical_prices
        .sort_index()
        .astype(float)
        .copy()
    )

    if len(history) < 12:

        raise ValueError(
            "At least 12 months of history are required."
        )

    if history.isna().any():

        raise ValueError(
            "Historical prices contain missing values."
        )

    forecast_dates = pd.date_range(
        start=history.index[-1]
        + pd.offsets.MonthBegin(1),
        periods=forecast_steps,
        freq="MS"
    )

    forecast_records = []

    for horizon, forecast_date in enumerate(
        forecast_dates,
        start=1
    ):

        month = forecast_date.month

        features = {
            "Crop": crop,

            "Month": month,

            "Month_Sin": np.sin(
                2 * np.pi * month / 12
            ),

            "Month_Cos": np.cos(
                2 * np.pi * month / 12
            )
        }

        for lag in [1, 2, 3, 6, 12]:

            features[f"Lag_{lag}"] = (
                history.iloc[-lag]
            )

        for window in [3, 6, 12]:

            recent_prices = history.iloc[
                -window:
            ]

            features[
                f"Rolling_Mean_{window}"
            ] = recent_prices.mean()

            features[
                f"Rolling_Std_{window}"
            ] = recent_prices.std(ddof=1)

        input_data = pd.DataFrame(
            [features]
        )[price_feature_columns]

        predicted_price = float(
            model.predict(input_data)[0]
        )

        if (
            not np.isfinite(predicted_price)
            or predicted_price <= 0
        ):

            raise ValueError(
                f"Invalid prediction for {crop} "
                f"on {forecast_date}"
            )

        forecast_records.append({
            "Crop": crop,
            "Date": forecast_date,
            "Forecast_Horizon": horizon,
            "Lag_1_Used": features["Lag_1"],
            "Predicted_Price": predicted_price
        })

        history.loc[forecast_date] = (
            predicted_price
        )

    return pd.DataFrame(forecast_records)



def statistical_price_forecast(
    history,
    model_name,
    steps=6
):

    if model_name == "ARIMA(1,1,1)":

        order = (1, 1, 1)
        seasonal_order = (0, 0, 0, 0)
        use_log = False

    elif model_name in ["SARIMA", "Log SARIMA"]:

        order = (1, 1, 1)
        seasonal_order = (1, 1, 0, 12)
        use_log = model_name == "Log SARIMA"

    else:

        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    training_values = (
        np.log(history) if use_log else history
    )

    with warnings.catch_warnings():

        warnings.simplefilter("ignore")

        fitted_model = SARIMAX(
            training_values,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=True,
            enforce_invertibility=True
        ).fit(
            disp=False,
            maxiter=200
        )

    predictions = np.asarray(
        fitted_model.forecast(steps=steps),
        dtype=float
    )

    if use_log:

        predictions = np.exp(predictions)

    if not fitted_model.mle_retvals.get(
        "converged", False
    ):

        raise ValueError(
            "Statistical model did not converge"
        )

    if (
        len(predictions) != steps
        or not np.isfinite(predictions).all()
        or (predictions <= 0).any()
    ):

        raise ValueError(
            "Invalid statistical price forecasts"
        )

    return predictions



def forecast_crop_price(crop, selling_month):

    # Validate crop name

    if crop not in service_crop_model_map:

        raise ValueError(
            f"Unsupported crop: {crop}"
        )

    # Convert selling month into a monthly date

    target_date = (
        pd.Timestamp(selling_month)
        .to_period("M")
        .to_timestamp()
    )

    # Calculate the forecasting horizon

    forecast_horizon = (

        (target_date.year
         - service_last_history_date.year) * 12

        +

        (target_date.month
         - service_last_history_date.month)
    )

    # Validate forecast horizon

    if forecast_horizon < 1:

        raise ValueError(
            "Selling month must be after "
            "the last historical month."
        )

    if forecast_horizon > service_max_horizon:

        raise ValueError(
            f"Forecast horizon cannot exceed "
            f"{service_max_horizon} months."
        )

    # 2. Identify the selected model

    selected_model = (
        service_crop_model_map[crop]
    )

    # 3. Retrieve historical prices

    crop_history = (

        service_price_history[
            service_price_history["Crop"] == crop
        ]
        .sort_values("Date")
        .set_index("Date")[
            service_price_target
        ]
        .asfreq("MS")
    )

    # 4. Generate the forecasting path

    if selected_model == "Original XGBoost":

        forecasts = recursive_xgb_price_forecast(

            model=service_original_xgb,

            crop=crop,

            historical_prices=crop_history,

            forecast_steps=forecast_horizon
        )

        predicted_price = float(

            forecasts["Predicted_Price"]
            .iloc[-1]
        )

    elif selected_model == "Tuned XGBoost":

        forecasts = recursive_xgb_price_forecast(

            model=service_tuned_xgb,

            crop=crop,

            historical_prices=crop_history,

            forecast_steps=forecast_horizon
        )

        predicted_price = float(

            forecasts["Predicted_Price"]
            .iloc[-1]
        )

    elif selected_model in [

        "ARIMA(1,1,1)",

        "SARIMA",

        "Log SARIMA"
    ]:

        predictions = statistical_price_forecast(

            history=crop_history,

            model_name=selected_model,

            steps=forecast_horizon
        )

        predicted_price = float(
            predictions[-1]
        )

   
    elif selected_model == "Seasonal Naive":

        same_month_prices = crop_history[
            crop_history.index.month == target_date.month
        ].dropna()

        if same_month_prices.empty:
            raise ValueError(
                "No historical seasonal price available."
            )

        predicted_price = float(
            same_month_prices.iloc[-1]
        )


    elif selected_model == "Last-Value Naive":

        predicted_price = float(
            crop_history.iloc[-1]
        )

    else:

        raise ValueError(
            f"Unsupported forecasting model: "
            f"{selected_model}"
        )

    # 5. Verify the predicted price

    if (
        not np.isfinite(predicted_price)
        or predicted_price <= 0
    ):

        raise ValueError(
            f"Invalid forecast for {crop}"
        )

    # 6. Retrieve uncertainty reference

    uncertainty = (

        service_price_uncertainty[
            service_price_uncertainty["Crop"]
            == crop
        ].iloc[0]
    )

    lower_error = float(
        uncertainty["Lower_Relative_Error"]
    )

    upper_error = float(
        uncertainty["Upper_Relative_Error"]
    )

    # Only 1, 3 and 6 month horizons were
    # used to calibrate historical error ranges.

    if forecast_horizon <= 6:

        lower_price = (
            predicted_price
            * (1 + lower_error)
        )

        upper_price = (
            predicted_price
            * (1 + upper_error)
        )

        interval_status = (
            "Experimental historical error range; "
            "no guaranteed coverage."
        )

    else:

        lower_price = None
        upper_price = None

        interval_status = (
            "Historical error range not provided "
            "beyond six months because calibration "
            "used 1, 3 and 6 month forecasts."
        )

    # 7. Retrieve forecasting reliability

    reliability = (

        service_price_reliability[
            service_price_reliability["Crop"]
            == crop
        ].iloc[0]
    )

    reliability_note = str(
        reliability["Reliability_Note"]
    )

    # Additional horizon warning

    if forecast_horizon not in [1, 3, 6]:

        reliability_note += (

            " This exact forecast horizon was "
            "not evaluated in rolling-origin testing."
        )

    # 8. Generate a seasonal benchmark

    same_month_reference = crop_history[
        crop_history.index.month == target_date.month
    ].dropna()

    if same_month_reference.empty:
        raise ValueError(
            "No historical seasonal benchmark is available."
        )

    seasonal_benchmark = float(same_month_reference.iloc[-1])

    # 9. Return all results

    result = {

        "Crop": crop,

        "Selected_Model": selected_model,

        "Forecast_Origin":
            service_last_history_date
            .strftime("%Y-%m-%d"),

        "Selling_Month":
            target_date.strftime("%Y-%m-%d"),

        "Forecast_Horizon":
            int(forecast_horizon),

        "Predicted_Price_LKR_per_kg":
            round(predicted_price, 2),

        "Lower_Price_LKR_per_kg":
            (
                round(lower_price, 2)
                if lower_price is not None
                else None
            ),

        "Upper_Price_LKR_per_kg":
            (
                round(upper_price, 2)
                if upper_price is not None
                else None
            ),

        "Seasonal_Benchmark_LKR_per_kg":
            round(seasonal_benchmark, 2),

        "Rolling_Test_MAE":
            round(
                float(
                    reliability["Rolling_Test_MAE"]
                ),
                2
            ),

        "Rolling_Test_MAPE_pct":
            round(
                float(
                    reliability[
                        "Rolling_Test_MAPE_pct"
                    ]
                ),
                2
            ),

        "Historical_Interval_Coverage_pct":
            round(
                float(
                    reliability[
                        "Interval_Coverage_pct"
                    ]
                ),
                2
            ),

        "Interval_Status":
            interval_status,

        "Reliability_Warning":
            reliability_note,

        "Price_Type": "Wholesale",

        "Forecast_Status":
            "Historical demonstration only",

        "Data_Freshness_Warning":
            (
                "Historical prices end in December "
                "2024. Updated observations and "
                "model refitting are required "
                "for current market forecasts."
            )
    }

    return result


from pathlib import Path
import json
import joblib


def initialize_price_service(models_dir=None):

    global service_crop_model_map
    global service_last_history_date
    global service_max_horizon
    global service_price_history
    global service_price_target
    global service_original_xgb
    global service_tuned_xgb
    global service_price_uncertainty
    global service_price_reliability
    global service_price_features
    global price_feature_columns
    global price_target_column

    if models_dir is None:
        models_dir = Path(__file__).resolve().parent.parent / "models"

    models_dir = Path(models_dir)

    with open(
        models_dir / "price_forecast_config.json",
        "r",
        encoding="utf-8"
    ) as file:
        config = json.load(file)

    service_crop_model_map = config["Crop_Model_Map"]

    service_price_features = config["Feature_Columns"]
    price_feature_columns = list(service_price_features)

    service_price_target = config["Target_Column"]
    price_target_column = service_price_target

    service_last_history_date = pd.Timestamp(
        config["Historical_Data_End"]
    ).to_period("M").to_timestamp()

    service_max_horizon = int(
        config["Maximum_Forecast_Horizon"]
    )

    service_original_xgb = joblib.load(
        models_dir / "price_xgb_original.joblib"
    )

    service_tuned_xgb = joblib.load(
        models_dir / "price_xgb_tuned.joblib"
    )

    service_price_history = pd.read_csv(
        models_dir / "price_forecast_history.csv"
    )

    service_price_history["Date"] = pd.to_datetime(
        service_price_history["Date"]
    )

    service_price_uncertainty = pd.read_csv(
        models_dir / "price_uncertainty_reference.csv"
    )

    service_price_reliability = pd.read_csv(
        models_dir / "price_reliability_reference.csv"
    )

    # Validate saved data

    assert service_price_target in service_price_history.columns

    assert len(service_crop_model_map) == 17

    assert 1 <= service_max_horizon <= 36

    assert (
        service_price_history["Date"].max()
        == service_last_history_date
    )

    for reference in [
        service_price_history,
        service_price_uncertainty,
        service_price_reliability
    ]:
        assert set(service_crop_model_map).issubset(
            set(reference["Crop"])
        )

    return {
        "status": "initialized",
        "supported_crops": len(service_crop_model_map),
        "historical_data_end": str(
            service_last_history_date.date()
        ),
        "maximum_forecast_horizon": service_max_horizon,
        "original_xgboost": "loaded",
        "tuned_xgboost": "loaded"
    }
