# 🚢 Exploración de Datos y Predicción de Supervivencia en el Titanic

Este proyecto tiene como objetivo **analizar y visualizar los datos de los pasajeros del Titanic** y, además, implementar un modelo de **Machine Learning** que prediga la probabilidad de supervivencia de un pasajero en base a sus características.  

Se construyó una aplicación interactiva con **Streamlit** que permite tanto la exploración visual del dataset como la prueba del modelo predictivo.  

---

## 🌐 Demo Online
👉 [Probar la aplicación aquí](https://titanic-exploration.streamlit.app/)

---

## 📊 Funcionalidades principales

### 🔎 Exploración de datos
- Vista tabular de los primeros registros del dataset.
- Distribución de pasajeros por:
  - Género (masculino/femenino).
  - Clase de ticket (1ª, 2ª y 3ª clase).
- Análisis visual de:
  - Edad de los pasajeros vs supervivencia.
  - Supervivencia según distintas variables.

### 📈 Visualizaciones
- **Plotly** → Gráficos interactivos (histogramas, distribuciones).
- **Seaborn + Matplotlib** → Visualizaciones estáticas para análisis detallado.
- Representaciones dinámicas que facilitan comprender patrones de supervivencia.

### 🤖 Modelo de Machine Learning
- Entrenamiento de un modelo para predecir la probabilidad de supervivencia.
- Variables de entrada:
  - Clase del pasajero (Pclass).
  - Sexo.
  - Edad.
  - Número de hermanos/esposos a bordo (SibSp).
  - Número de padres/hijos a bordo (Parch).
  - Tarifa del boleto (Fare).
- Salida:
  - Probabilidad de supervivencia en porcentaje ✅.

### 🖥️ Interfaz Streamlit
- Página principal con introducción al proyecto.
- Secciones organizadas:
  1. **Datos de pasajeros** → Vista rápida del dataset.
  2. **Exploración visual** → Gráficos comparativos.
  3. **Predicción** → Formulario interactivo donde el usuario introduce características y obtiene la probabilidad estimada de supervivencia.

---

## 🛠️ Tecnologías utilizadas
- **Python** → Lenguaje principal.
- **Streamlit** → Framework para construir la aplicación interactiva.
- **Pandas** → Manipulación y limpieza de datos.
- **NumPy** → Cálculos numéricos.
- **Seaborn** → Gráficos estadísticos.
- **Matplotlib** → Visualizaciones base.
- **Plotly** → Visualizaciones interactivas.
- **Scikit-learn** → Construcción del modelo de predicción.


---

## 👨‍💻 Autor
**German Hernandez**  
📧 Email: german.hernandez2902@gmail.com  
📱 WhatsApp: [+57 3196022171](https://wa.me/573196022171)

---

✨ Proyecto desarrollado como parte de mi portafolio de **Data Science y Machine Learning**, con énfasis en la integración de **visualización interactiva** y **modelado predictivo**.
