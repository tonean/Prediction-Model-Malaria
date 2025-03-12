import os
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from shapely.geometry import mapping
import matplotlib.pyplot as plt
from zipfile import ZipFile
import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
from datetime import datetime, timedelta
import folium
from folium.plugins import HeatMap

class WorldClimProcessor:
    """
    A class to process WorldClim GeoTIFF files and extract climate data for specific regions
    to use in malaria prediction models.
    """
    
    def __init__(self, data_dir="worldclim_data"):
        """
        Initialize the processor with the directory containing WorldClim data.
        
        Parameters:
        -----------
        data_dir : str
            Directory where WorldClim data is stored or will be extracted
        """
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
    def extract_zip_files(self, zip_dir):
        """
        Extract all WorldClim zip files to the data directory.
        
        Parameters:
        -----------
        zip_dir : str
            Directory containing downloaded WorldClim zip files
        """
        print(f"Extracting WorldClim zip files from {zip_dir}...")
        
        zip_files = glob.glob(os.path.join(zip_dir, "*.zip"))
        
        for zip_file in zip_files:
            zip_name = os.path.basename(zip_file).replace('.zip', '')
            extract_dir = os.path.join(self.data_dir, zip_name)
            os.makedirs(extract_dir, exist_ok=True)
            
            print(f"Extracting {zip_file} to {extract_dir}")
            with ZipFile(zip_file, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)
        
        print(f"Extracted {len(zip_files)} zip files.")
    
    def list_available_files(self):
        """
        List all available GeoTIFF files in the data directory.
        
        Returns:
        --------
        dict
            Dictionary with categories of files found
        """
        precipitation_files = glob.glob(os.path.join("/Users/toneanmorgan/Desktop/Malaria_Model_Prediction", "data", "precipitation", "wc2.1_10m_prec_0[2-9].tif"), recursive=True) + \
                            glob.glob(os.path.join("/Users/toneanmorgan/Desktop/Malaria_Model_Prediction", "data", "precipitation", "wc2.1_10m_prec_1[0-2].tif"), recursive=True)

        temperature_files = glob.glob(os.path.join("/Users/toneanmorgan/Desktop/Malaria_Model_Prediction", "data", "average_temperature", "wc2.1_10m_tavg_0[2-9].tif"), recursive=True) + \
                            glob.glob(os.path.join("/Users/toneanmorgan/Desktop/Malaria_Model_Prediction", "data", "average_temperature", "wc2.1_10m_tavg_1[0-2].tif"), recursive=True) + \
                          glob.glob(os.path.join("/Users/toneanmorgan/Desktop/Malaria_Model_Prediction", "data", "minimum_temperature", "wc2.1_10m_tmin_0[2-9].tif"), recursive=True) + \
                            glob.glob(os.path.join("/Users/toneanmorgan/Desktop/Malaria_Model_Prediction", "data", "minimum_temperature", "wc2.1_10m_tmin_1[0-2].tif"), recursive=True) + \
                          glob.glob(os.path.join("/Users/toneanmorgan/Desktop/Malaria_Model_Prediction", "data", "maximum_temperature", "wc2.1_10m_tmax_0[2-9].tif"), recursive=True) + \
                            glob.glob(os.path.join("/Users/toneanmorgan/Desktop/Malaria_Model_Prediction", "data", "maximum_temperature", "wc2.1_10m_tmax_1[0-2].tif"), recursive=True)

        bioclim_files = glob.glob(os.path.join("/Users/toneanmorgan/Desktop/Malaria_Model_Prediction", "data", "bioclimatic_variables", "wc2.1_10m_wind_0[2-9].tif"), recursive=True) + \
                        glob.glob(os.path.join("/Users/toneanmorgan/Desktop/Malaria_Model_Prediction", "data", "bioclimatic_variables", "wc2.1_10m_wind_1[0-2].tif"), recursive=True)

        elevation_files = glob.glob(os.path.join("/Users/toneanmorgan/Desktop/Malaria_Model_Prediction", "data", "solar_radiation", "wc2.1_10m_srad_1[0-2].tif"), recursive=True) 
        
        results = {
            "precipitation": precipitation_files,
            "temperature": temperature_files,
            "bioclim": bioclim_files,
            "elevation": elevation_files
        }
        
        print("WorldClim files found:")
        for category, files in results.items():
            print(f"  {category}: {len(files)} files")
            if len(files) > 0:
                print(f"    Example: {os.path.basename(files[0])}")
        
        return results
    
    def extract_data_for_countries(self, countries_shapefile, climate_file, output_csv=None):
        """
        Extract climate data for a set of countries from a WorldClim GeoTIFF file.
        
        Parameters:
        -----------
        countries_shapefile : str
            Path to a shapefile containing country boundaries
        climate_file : str
            Path to a WorldClim GeoTIFF file
        output_csv : str, optional
            Path to save the output CSV file
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with extracted climate data for each country
        """
        print(f"Extracting data from {os.path.basename(climate_file)} for countries in {countries_shapefile}")
        
        countries = gpd.read_file(countries_shapefile)
        
        with rasterio.open(climate_file) as src:
            variable_name = os.path.basename(climate_file).split('_')[0]  # e.g., 'prec', 'tavg'
            
            # Get month number if it's a monthly file
            month = None
            filename = os.path.basename(climate_file)
            if '_' in filename and filename.split('_')[1].replace('.tif', '').isdigit():
                month = int(filename.split('_')[1].replace('.tif', ''))
            
            results = []
            for idx, country in countries.iterrows():
                country_name = country['NAME'] if 'NAME' in country else country['name'] if 'name' in country else f"Country_{idx}"
                country_code = country['ISO'] if 'ISO' in country else country['iso'] if 'iso' in country else f"Code_{idx}"
                
                try:
                    geom = [mapping(country.geometry)]
                    
                    out_image, out_transform = mask(src, geom, crop=True, nodata=src.nodata)
                    
                    values = out_image[0]
                    valid_values = values[values != src.nodata] if src.nodata is not None else values.flatten()
                    
                    if len(valid_values) > 0:
                        mean_value = np.mean(valid_values)
                        median_value = np.median(valid_values)
                        min_value = np.min(valid_values)
                        max_value = np.max(valid_values)
                        
                        results.append({
                            'Country': country_name,
                            'ISO': country_code,
                            'Variable': variable_name,
                            'Month': month,
                            'Mean': mean_value,
                            'Median': median_value,
                            'Min': min_value,
                            'Max': max_value,
                            'Count': len(valid_values)
                        })
                    else:
                        print(f"No valid data for {country_name}")
                
                except Exception as e:
                    print(f"Error processing {country_name}: {e}")
            
            results_df = pd.DataFrame(results)
            
            if output_csv:
                results_df.to_csv(output_csv, index=False)
                print(f"Results saved to {output_csv}")
            
            return results_df
    
    def process_all_monthly_files(self, countries_shapefile, variable_pattern="prec_10m", output_dir=None):
        """
        Process all monthly files for a specific climate variable.
        
        Parameters:
        -----------
        countries_shapefile : str
            Path to a shapefile containing country boundaries
        variable_pattern : str
            Pattern to match specific climate files, e.g., "prec_10m"
        output_dir : str, optional
            Directory to save output CSV files
            
        Returns:
        --------
        pd.DataFrame
            Combined DataFrame with data for all months
        """
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        pattern = os.path.join(self.data_dir, f"**/{variable_pattern}_*.tif")
        files = glob.glob(pattern, recursive=True)
        
        if not files:
            print(f"No files found matching pattern {pattern}")
            return None
        
        print(f"Found {len(files)} files matching pattern {variable_pattern}")
        
        all_results = []
        for climate_file in files:
            file_name = os.path.basename(climate_file)
            
            if output_dir:
                output_csv = os.path.join(output_dir, f"{file_name.replace('.tif', '.csv')}")
            else:
                output_csv = None
            
            results = self.extract_data_for_countries(countries_shapefile, climate_file, output_csv)
            all_results.append(results)
        
        if all_results:
            combined_results = pd.concat(all_results, ignore_index=True)
            
            if output_dir:
                combined_csv = os.path.join(output_dir, f"{variable_pattern}_all_months.csv")
                combined_results.to_csv(combined_csv, index=False)
                print(f"Combined results saved to {combined_csv}")
            
            return combined_results
        
        return None
    
    def process_bioclim_files(self, countries_shapefile, resolution="10m", output_dir=None):
        """
        Process all bioclimatic variable files.
        
        Parameters:
        -----------
        countries_shapefile : str
            Path to a shapefile containing country boundaries
        resolution : str
            Resolution of the bioclim files, e.g., "10m"
        output_dir : str, optional
            Directory to save output CSV files
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with bioclim data for all countries
        """
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        # Find all bioclim files
        pattern = os.path.join(self.data_dir, f"**/bio_*_{resolution}.tif")
        files = glob.glob(pattern, recursive=True)
        
        if not files:
            print(f"No bioclim files found matching pattern {pattern}")
            return None
        
        print(f"Found {len(files)} bioclim files")
        
        # Process each file
        all_results = []
        for climate_file in files:
            file_name = os.path.basename(climate_file)
            
            if output_dir:
                output_csv = os.path.join(output_dir, f"{file_name.replace('.tif', '.csv')}")
            else:
                output_csv = None
            
            results = self.extract_data_for_countries(countries_shapefile, climate_file, output_csv)
            all_results.append(results)
        
        # Combine all results
        if all_results:
            combined_results = pd.concat(all_results, ignore_index=True)
            
            if output_dir:
                combined_csv = os.path.join(output_dir, f"bioclim_{resolution}_all.csv")
                combined_results.to_csv(combined_csv, index=False)
                print(f"Combined bioclim results saved to {combined_csv}")
            
            return combined_results
        
        return None
    
    def pivot_monthly_data_to_country_year_format(self, monthly_data, year=2000):
        """
        Pivot monthly climate data to a format compatible with the malaria prediction model.
        
        Parameters:
        -----------
        monthly_data : pd.DataFrame
            DataFrame with monthly climate data as produced by process_all_monthly_files
        year : int
            Year to assign to the data (WorldClim represents long-term averages)
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with climate data formatted for the prediction model
        """
        df = monthly_data.copy()
        
        df['Year'] = year
        
        pivot_columns = ['Country', 'ISO', 'Year', 'Variable']
        value_columns = ['Mean', 'Median', 'Min', 'Max']
        
        formatted_dfs = []
        
        for value_col in value_columns:
            df[f"{value_col}_with_month"] = df.apply(
                lambda x: f"{x['Variable']}_{x['Month']:02d}_{value_col.lower()}", axis=1
            )
            
            pivoted = df.pivot_table(
                index=pivot_columns,
                columns='Month',
                values=value_col,
                aggfunc='mean'
            ).reset_index()
            
            month_cols = [col for col in pivoted.columns if isinstance(col, int)]
            rename_dict = {month: f"{df['Variable'].iloc[0]}_{month:02d}_{value_col.lower()}" 
                         for month in month_cols}
            pivoted.rename(columns=rename_dict, inplace=True)
            
            formatted_dfs.append(pivoted)
        
        result = formatted_dfs[0]
        for df in formatted_dfs[1:]:
            result = pd.merge(result, df, on=pivot_columns)
        
        return result
    
    def create_annual_climate_features(self, monthly_data):
        """
        Create annual features from monthly climate data.
        
        Parameters:
        -----------
        monthly_data : pd.DataFrame
            DataFrame with monthly climate data
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with annual climate features
        """
        df = monthly_data.copy()
        
        variables = df['Variable'].unique()
        
        countries = df['Country'].unique()
        
        results = []
        
        for country in countries:
            country_data = df[df['Country'] == country]
            
            iso = country_data['ISO'].iloc[0]
            
            country_features = {
                'Country': country,
                'ISO': iso,
                'Year': 2000  
            }
            
            for variable in variables:
                var_data = country_data[country_data['Variable'] == variable]
                
                if len(var_data) > 0:
                    annual_mean = var_data['Mean'].mean()
                    country_features[f"{variable}_annual_mean"] = annual_mean
                    
                    # Calculate seasonal indices
                    if len(var_data) >= 12:  # We need all months for seasonal calculations
                        # Group months by season (using Northern Hemisphere seasons for simplicity)
                        # Winter: Dec, Jan, Feb (12, 1, 2)
                        # Spring: Mar, Apr, May (3, 4, 5)
                        # Summer: Jun, Jul, Aug (6, 7, 8)
                        # Autumn: Sep, Oct, Nov (9, 10, 11)
                        
                        winter_months = var_data[var_data['Month'].isin([12, 1, 2])]['Mean'].mean()
                        spring_months = var_data[var_data['Month'].isin([3, 4, 5])]['Mean'].mean()
                        summer_months = var_data[var_data['Month'].isin([6, 7, 8])]['Mean'].mean()
                        autumn_months = var_data[var_data['Month'].isin([9, 10, 11])]['Mean'].mean()
                        
                        country_features[f"{variable}_winter_mean"] = winter_months
                        country_features[f"{variable}_spring_mean"] = spring_months
                        country_features[f"{variable}_summer_mean"] = summer_months
                        country_features[f"{variable}_autumn_mean"] = autumn_months
                        
                        # Calculate variability
                        monthly_std = var_data['Mean'].std()
                        country_features[f"{variable}_monthly_variability"] = monthly_std
                        
                        # Calculate extreme month indices
                        max_month = var_data.loc[var_data['Mean'].idxmax()]
                        min_month = var_data.loc[var_data['Mean'].idxmin()]
                        
                        country_features[f"{variable}_max_month"] = max_month['Month']
                        country_features[f"{variable}_max_value"] = max_month['Mean']
                        country_features[f"{variable}_min_month"] = min_month['Month']
                        country_features[f"{variable}_min_value"] = min_month['Mean']
                        
                        # Calculate range
                        value_range = max_month['Mean'] - min_month['Mean']
                        country_features[f"{variable}_annual_range"] = value_range
            
            results.append(country_features)
        
        return pd.DataFrame(results)
    
    def combine_climate_features_with_malaria_data(self, climate_features, malaria_data, 
                                                 country_col='Country', year_col='Year'):
        """
        Combine climate features with malaria case data.
        
        Parameters:
        -----------
        climate_features : pd.DataFrame
            DataFrame with climate features
        malaria_data : pd.DataFrame
            DataFrame with malaria case data
        country_col : str
            Name of the country column in both DataFrames
        year_col : str
            Name of the year column in both DataFrames
            
        Returns:
        --------
        pd.DataFrame
            Combined DataFrame with malaria and climate data
        """
        combined_data = malaria_data.copy()
        
        climate_features_copy = climate_features.copy()
        
        if country_col != 'Country':
            climate_features_copy.rename(columns={'Country': country_col}, inplace=True)
        
        if year_col != 'Year':
            climate_features_copy.rename(columns={'Year': year_col}, inplace=True)
        
        merge_cols = [country_col, year_col]
        combined_data = pd.merge(combined_data, climate_features_copy, on=merge_cols, how='left')
        
        print(f"Combined data shape: {combined_data.shape}")
        print(f"Number of climate features added: {len(climate_features_copy.columns) - len(merge_cols)}")
        
        return combined_data
    
    def visualize_climate_variable(self, climate_data, variable, countries_shapefile=None):
        """
        Visualize a climate variable across countries.
        
        Parameters:
        -----------
        climate_data : pd.DataFrame
            DataFrame with climate data
        variable : str
            Name of the variable to visualize
        countries_shapefile : str, optional
            Path to a shapefile for plotting countries
        """
        plt.figure(figsize=(12, 8))
        
        if countries_shapefile and variable in climate_data.columns:
            # Create a GeoDataFrame for visualization
            countries = gpd.read_file(countries_shapefile)
            
            # Merge with climate data
            merged = countries.merge(climate_data, left_on='ISO', right_on='ISO')
            
            # Plot
            vmin = merged[variable].min()
            vmax = merged[variable].max()
            
            ax = merged.plot(column=variable, figsize=(12, 8), cmap='viridis', 
                           legend=True, vmin=vmin, vmax=vmax)
            
            # Customize plot
            ax.set_title(f"{variable} by Country")
            ax.set_axis_off()
            
        else:
            # Create a bar chart
            if 'Country' in climate_data.columns and variable in climate_data.columns:
                data_to_plot = climate_data.sort_values(variable, ascending=False)
                
                plt.bar(data_to_plot['Country'], data_to_plot[variable])
                plt.xlabel('Country')
                plt.ylabel(variable)
                plt.title(f"{variable} by Country")
                plt.xticks(rotation=90)
                plt.tight_layout()
            else:
                print(f"Cannot plot: missing 'Country' column or '{variable}' column")
                return
        
        plt.savefig(f"{variable}_by_country.png")
        plt.close()

class MalariaPredictionModel:
    """
    A class to train and make predictions for malaria outbreaks using climate and historical data.
    """
    
    def __init__(self, outbreak_threshold_percentile=90):
        """
        Initialize the prediction model
        
        Parameters:
        -----------
        outbreak_threshold_percentile : int
            Percentile above which cases are considered an outbreak
        """
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.outbreak_threshold = None
        self.outbreak_threshold_percentile = outbreak_threshold_percentile
    
    def prepare_features(self, data, target_col='malaria_cases', drop_cols=None):
        """
        Prepare features and convert target to binary outbreak indicator
        """
        if drop_cols is None:
            drop_cols = ['Country', 'ISO', 'Year', target_col]
        else:
            drop_cols = list(set(drop_cols + [target_col]))
            
        # Remove any non-numeric columns
        numeric_cols = data.select_dtypes(include=['float64', 'int64']).columns
        data_numeric = data[numeric_cols]
        
        # Separate features and target
        y = data[target_col]
        X = data_numeric.drop(columns=[col for col in drop_cols if col in data_numeric.columns])
        
        # Store feature columns for later use
        self.feature_columns = X.columns.tolist()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
        
        # Calculate outbreak threshold
        self.outbreak_threshold = np.percentile(data[target_col], self.outbreak_threshold_percentile)
        
        # Convert target to binary (1 for outbreak, 0 for no outbreak)
        y = (data[target_col] > self.outbreak_threshold).astype(int)
        
        return X_scaled, y
    
    def train(self, X, y, test_size=0.2, random_state=42):
        """Train the outbreak prediction model"""
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Initialize and train the model
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            random_state=random_state
        )
        
        self.model.fit(X_train, y_train)
        
        # Calculate metrics
        y_pred_train = self.model.predict(X_train)
        y_pred_test = self.model.predict(X_test)
        y_pred_proba_test = self.model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'train_accuracy': accuracy_score(y_train, y_pred_train),
            'test_accuracy': accuracy_score(y_test, y_pred_test),
            'precision': precision_score(y_test, y_pred_test),
            'recall': recall_score(y_test, y_pred_test),
            'f1': f1_score(y_test, y_pred_test),
            'feature_importance': dict(zip(X.columns, self.model.feature_importances_))
        }
        
        return metrics
    
    def predict_outbreaks(self, features, locations):
        """
        Predict probability of malaria outbreaks for given locations
        
        Parameters:
        -----------
        features : pd.DataFrame
            Climate and other features for prediction
        locations : pd.DataFrame
            DataFrame with latitude and longitude for each location
            
        Returns:
        --------
        pd.DataFrame
            Predictions with outbreak probabilities and locations
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
            
        # Scale features
        features_scaled = self.scaler.transform(features[self.feature_columns])
        
        # Get outbreak probabilities
        outbreak_proba = self.model.predict_proba(features_scaled)[:, 1]
        
        # Combine predictions with locations
        predictions = pd.DataFrame({
            'latitude': locations['latitude'],
            'longitude': locations['longitude'],
            'outbreak_probability': outbreak_proba,
            'is_outbreak': outbreak_proba > 0.5
        })
        
        return predictions
    
    def visualize_predictions(self, predictions, map_center=None):
        """
        Create an interactive map showing predicted outbreak probabilities
        
        Parameters:
        -----------
        predictions : pd.DataFrame
            DataFrame with predictions and locations
        map_center : tuple
            (latitude, longitude) for map center
        """
        if map_center is None:
            map_center = [predictions['latitude'].mean(), 
                         predictions['longitude'].mean()]
        
        # Create map
        m = folium.Map(location=map_center, zoom_start=4)
        
        # Add heatmap of outbreak probabilities
        heat_data = [[row['latitude'], row['longitude'], row['outbreak_probability']] 
                    for _, row in predictions.iterrows()]
        HeatMap(heat_data).add_to(m)
        
        # Add markers for high-risk areas
        for _, row in predictions[predictions['outbreak_probability'] > 0.7].iterrows():
            folium.CircleMarker(
                location=[row['latitude'], row['longitude']],
                radius=8,
                color='red',
                fill=True,
                popup=f"Outbreak Probability: {row['outbreak_probability']:.2f}"
            ).add_to(m)
        
        # Save map
        m.save('outbreak_predictions.html')

# Example usage
if __name__ == "__main__":
    # Initialize the processor
    processor = WorldClimProcessor()
    
    # Extract WorldClim zip files if needed
    # processor.extract_zip_files("downloads")
    
    # List available files
    files = processor.list_available_files()
    
    # Assuming you have a countries shapefile (if not, you can download from Natural Earth)
    countries_shapefile = "/Users/toneanmorgan/Desktop/ne_10m_admin_0_countries/ne_10m_admin_0_countries.shp"
    
    # Process monthly precipitation data
    prec_data = processor.process_all_monthly_files(
        countries_shapefile=countries_shapefile,
        variable_pattern="prec_10m",
        output_dir="processed_climate_data"
    )
    
    # Process monthly temperature data
    temp_data = processor.process_all_monthly_files(
        countries_shapefile=countries_shapefile,
        variable_pattern="tavg_10m",
        output_dir="processed_climate_data"
    )
    
    # Process bioclim data
    bioclim_data = processor.process_bioclim_files(
        countries_shapefile=countries_shapefile,
        resolution="10m",
        output_dir="processed_climate_data"
    )
    
    # Create annual climate features
    if prec_data is not None:
        annual_prec_features = processor.create_annual_climate_features(prec_data)
        annual_prec_features.to_csv("processed_climate_data/annual_precipitation_features.csv", index=False)
    
    if temp_data is not None:
        annual_temp_features = processor.create_annual_climate_features(temp_data)
        annual_temp_features.to_csv("processed_climate_data/annual_temperature_features.csv", index=False)
    
    # Combine all climate features
    all_features_list = []
    
    if 'annual_prec_features' in locals():
        all_features_list.append(annual_prec_features)
    
    if 'annual_temp_features' in locals():
        all_features_list.append(annual_temp_features)
    
    if all_features_list:
        all_climate_features = pd.merge(all_features_list[0], all_features_list[1], on=['Country', 'ISO', 'Year'])
        all_climate_features.to_csv("processed_climate_data/all_climate_features.csv", index=False)
        
    # Combine climate features with historical malaria data
    combined_data = pd.read_csv("/Users/toneanmorgan/Desktop/Malaria_Model_Prediction/data/malaria_data.xlsx")

    
    # Add location data
    locations = pd.read_csv("location_data.csv")  # Need latitude/longitude for each location
    
    # Initialize and train the model
    predictor = MalariaPredictionModel(outbreak_threshold_percentile=90)
    
    X, y = predictor.prepare_features(combined_data, target_col='malaria_cases')
    
    # Train the model
    metrics = predictor.train(X, y)
    print("Model Performance:", metrics)
    
    # Make predictions for new data
    new_data = pd.read_csv("new_climate_data.csv")
    predictions = predictor.predict_outbreaks(new_data, locations)
    
    predictor.visualize_predictions(predictions)