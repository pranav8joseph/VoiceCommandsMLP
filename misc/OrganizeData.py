import numpy as np
import pandas as pd
import os

def load_all_data(person_path, prefix, file_range):
    """
    Load and combine data from multiple .npy files for a given person.
    """
    data = []
    for i in file_range:
        file_path = f'{person_path}/{prefix}{i}.npy'
        if os.path.exists(file_path):
            mfccs = np.load(file_path)
            data.append(mfccs)
        else:
            print(f"File not found: {file_path}")
            continue

    return np.vstack(data) if data else None  # Combine all data into a single numpy array

# Load all data for Pranav (files 1-10)
pranav_data = load_all_data('MachineLearning/data/PranavVoice', 'Pranav_mfccs_', range(1, 11))

# Load all data for Ari (files 11-20)
ari_data = load_all_data('MachineLearning/data/AriVoice', 'Ari_mfccs_', range(11, 21))


def format_data_for_regression(data):
    """
    Format the data for linear regression.
    """
    # Assuming we use the first column as x and the second as y
    x_y_data = data[:, [0, 1]]
    
    # Format it like the image
    formatted_data = "\n".join([f"{x},{y}" for x, y in x_y_data])
    
    return formatted_data

# Format data for Pranav
pranav_formatted_data = format_data_for_regression(pranav_data)

# Format data for Ari
ari_formatted_data = format_data_for_regression(ari_data)


# Print the formatted data for Pranav
print("Pranav's Formatted Data:")
print(pranav_formatted_data)

# Save the formatted data to a CSV file
with open('pranav_formatted_data.csv', 'w') as f:
    f.write(pranav_formatted_data)

# Print the formatted data for Ari
print("\nAri's Formatted Data:")
print(ari_formatted_data)

# Save the formatted data to a CSV file
with open('ari_formatted_data.csv', 'w') as f:
    f.write(ari_formatted_data)
