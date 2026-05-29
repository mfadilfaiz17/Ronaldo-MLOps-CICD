import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import mlflow
import warnings
warnings.filterwarnings('ignore')

def main():
    print("Membaca dataset...")
    df = pd.read_csv('ronaldo_preprocessed.csv')
    X = df.drop(columns=['goal_method_encoded'])
    y = df['goal_method_encoded']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Mengaktifkan Autologging Scikit-Learn
    mlflow.autolog()

    with mlflow.start_run(run_name="Basic_Autolog_Run"):
        print("Melatih model dengan parameter default...")
        rf = RandomForestClassifier(random_state=42)
        rf.fit(X_train, y_train)
        
        # Prediksi sederhana (metrik akan dicatat otomatis oleh autolog)
        rf.score(X_test, y_test)
        print("Pelatihan selesai. Metrik dicatat secara lokal via Autolog.")

if __name__ == "__main__":
    main()