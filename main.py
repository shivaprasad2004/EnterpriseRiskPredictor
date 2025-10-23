# main.py
import yaml
from src.data_prep import load_and_preprocess
from src.train import train_models
from src.evaluate import evaluate_models

def main():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    preprocessor, X_train, X_test, y_train, y_test = load_and_preprocess(config)
    models = train_models(preprocessor, X_train, y_train, config)
    evaluate_models(models, preprocessor, X_test, y_test)

if __name__ == "__main__":
    main()
