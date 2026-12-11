import argparse
import yaml
import ast

def update_nested_dict(d, key_path, value):
    """Recursively updates a nested dictionary using a dot-notation key path."""
    keys = key_path.split('.')
    for key in keys[:-1]:
        d = d.setdefault(key, {})
    d[keys[-1]] = value

def parse_dynamic_config():
    """
    Parses the base --config file, then dynamically overrides any nested 
    YAML values passed via CLI using dot notation.
    """
    parser = argparse.ArgumentParser(description="Dynamic Config Pipeline")
    parser.add_argument(
        "--config", 
        type=str, 
        required=True,
        help="Path to the base YAML configuration file."
    )
    
    # parse_known_args splits defined args (--config) from everything else
    args, unknown_args = parser.parse_known_args()

    # 1. Load the base YAML
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # 2. Dynamically parse and override unknown arguments
    current_key = None
    for arg in unknown_args:
        if arg.startswith("--"):
            current_key = arg[2:] # Strip the '--' prefix
        elif current_key is not None:
            # Safely evaluate the string to native Python types (int, float, list, bool)
            try:
                parsed_value = ast.literal_eval(arg)
            except (ValueError, SyntaxError):
                parsed_value = arg # Fallback to string if it's just a regular word
            
            # Update the config dictionary
            update_nested_dict(config, current_key, parsed_value)
            print(f"CLI Override: {current_key} = {parsed_value}")
            current_key = None

    return config