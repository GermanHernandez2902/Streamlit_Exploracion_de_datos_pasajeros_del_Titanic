# Importación de librerías necesarias
import seaborn as sns
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Función que entrena y devuelve un modelo de clasificación
def get_model():    
    # Carga del dataset Titanic desde seaborn
    titanic = sns.load_dataset('titanic')

    # Eliminamos columnas innecesarias o redundantes
    titanic = titanic.drop(columns=[
        'deck', 'embark_town', 'alive', 'class', 
        'who', 'adult_male', 'alone'
    ])
    

    # Rellenamos los valores faltantes en la columna 'age' con la mediana
    titanic['age'].fillna(titanic['age'].median(), inplace=True)

    # Rellenamos los valores faltantes en la columna 'embarked' con la moda
    titanic['embarked'].fillna(titanic['embarked'].mode()[0], inplace=True)

    # Convertimos variables categóricas a variables dummy (codificación one-hot)
    titanic = pd.get_dummies(titanic, columns=['sex', 'embarked'], drop_first=True)

    # Eliminamos filas con valores nulos en la columna 'fare'
    titanic.dropna(subset=['fare'], inplace=True)

    # Separación entre características (X) y variable objetivo (y)
    X = titanic.drop(columns=['survived'])
    y = titanic['survived']

    # División del dataset en entrenamiento y prueba (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Definición y entrenamiento del modelo Random Forest
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Predicciones (no necesarias si solo quieres el modelo, pero útil para testing)
    y_pred = model.predict(X_test)

    return model

# Código de prueba si el script se ejecuta directamente
if __name__ == "__main__":
    print("Titanic AI Model")

