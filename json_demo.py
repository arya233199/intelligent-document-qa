
import json

from pathlib import Path


configuration = {
    "document": "cv.pdf",
    "chunk_size": 50,
    "overlap": 10,
    "embedding_dimension": 384,
    "normalised": True
}


# Create the storage directory
storage_dir = Path("demo_storage")

storage_dir.mkdir(
    parents=True,
    exist_ok=True
)


# Define the JSON file location
file_path = storage_dir / "config.json"


# Save the Python dictionary as JSON
with open(file_path, "w", encoding="utf-8") as file:

    json.dump(
        configuration,
        file,
        indent=4
    )


print("Configuration saved successfully!")


# Read the JSON file
with open(file_path, "r", encoding="utf-8") as file:

    loaded_configuration = json.load(file)


print("\nLoaded configuration:")

print(loaded_configuration)

print("\nChunk size:")

print(loaded_configuration["chunk_size"])

print("\nData type:")

print(type(loaded_configuration))

print("\nConfigurations match:")

print(configuration == loaded_configuration)
