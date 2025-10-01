# Importamos el modelo de predicción del archivo titanic_ai_model
import streamlit as st 
import requests
import pandas as pd
import plotly.express as px
import copy
from titanic_ai_model import get_model  

# Configuración inicial de la página de Streamlit
st.set_page_config(
    page_title="Conquer Blocks - Titanic",  # Título de la página
    page_icon="🧊",                         # Ícono de la pestaña
    layout="wide",                          # Layout amplio
    initial_sidebar_state="expanded",       # Sidebar expandida por defecto
)

# Inicializamos los DataFrames en session_state si no existen
if 'df' not in st.session_state:
    st.session_state['df'] = pd.DataFrame()
    
if 'df_fil' not in st.session_state:
    st.session_state['df_fil'] = pd.DataFrame()

# Función para limpiar y transformar el dataset
def clean_data(df):
    
    # Diccionarios para mapear valores numéricos a etiquetas
    survived_dict = {1: "Yes", 0: "No"}    
    pclass_dict = {1: "1st", 2: "2nd", 3: "3rd"}    
    embarkment_dict = {"C" : "Cherbourg", "Q" : "Queenstown", "S" : "Southampton"}
    
    # Reemplazamos los valores numéricos por etiquetas legibles
    df.replace({"Survived": survived_dict}, inplace=True)
    df.replace({"Pclass": pclass_dict}, inplace=True)
    df.replace({"Embarked": embarkment_dict}, inplace=True)
    
    # Eliminamos filas con valores nulos en columnas clave
    df.dropna(subset=['Fare'], inplace=True)
    df.dropna(subset=['Age'], inplace=True)
    df.dropna(subset=['Embarked'], inplace=True)
    
    # Añadimos una columna auxiliar con valor 1 para facilitar conteos
    df['count'] = 1
        
    return df

# Función para cargar los datos desde S3 y limpiarlos (con cache)
@st.cache_data
def get_data(url_s3):

    df = pd.read_csv(url_s3)  # Leemos el CSV desde la URL
    df = clean_data(df)       # Limpiamos los datos
    
    return df

# Función para obtener los valores únicos de una columna (con cache)
@st.cache_data
def get_values(col):
    
    return sorted(st.session_state['df'][col].dropna().unique())

# Función para filtrar el DataFrame según los filtros seleccionados
def update_df():

    st.session_state['df_fil'] = st.session_state['df'][
        (st.session_state["df"]["Survived"].isin(st.session_state["Survived"])) &
        (st.session_state["df"]["Pclass"].isin(st.session_state["Pclass"])) &
        (st.session_state["df"]["Sex"].isin(st.session_state["Sex"])) &
        (st.session_state["df"]["Embarked"].isin(st.session_state["Embarked"])) & 
        ((st.session_state["df"]["Age"] >= st.session_state["Age"][0]) & (st.session_state["df"]["Age"] <= st.session_state["Age"][1])) &
        ((st.session_state["df"]["SibSp"] >= st.session_state["SibSp"][0]) & (st.session_state["df"]["SibSp"] <= st.session_state["SibSp"][1])) &
        ((st.session_state["df"]["Parch"] >= st.session_state["Parch"][0]) & (st.session_state["df"]["Parch"] <= st.session_state["Parch"][1])) &
        ((st.session_state["df"]["Fare"] >= st.session_state["Fare"][0]) & (st.session_state["df"]["Fare"] <= st.session_state["Fare"][1])) 
        ]

# Función para generar distintos tipos de gráficos con Plotly
def generate_plot(var1, var2, var3, color_var, num_var, plot_type):

    if plot_type == "Bar":
        # Gráfico de barras
        fig = px.bar(
                st.session_state['df_fil'],
                x = var1,
                y = num_var,
                color = color_var,
                )
                
    elif plot_type == "Pie":
        # Gráfico circular
        fig = px.pie(
                st.session_state['df_fil'],
                values = num_var,
                names = var1,
                )
                
    elif plot_type == "Scatter":
        # Diagrama de dispersión
        fig = px.scatter(
                st.session_state['df_fil'],
                x = var1,
                y = var2,
                size = num_var,
                color=color_var,
                )
                
    elif plot_type == "Heatmap":
        # Mapa de calor
        fig = px.density_heatmap(
                st.session_state['df_fil'],
                x = var1,
                y = var2,
                z = num_var,
                text_auto=True,
                )
                
    elif plot_type == "Treemap":
        # Diagrama de árbol
        fig = px.treemap(
                st.session_state['df_fil'],
                path = [var1, var2, var3],
                values = num_var,
                color = color_var,
                )
                
    return fig  # Devolvemos el objeto figura de Plotly

# URL del dataset alojado en S3
url_s3 = r"https://conquerblocks-streamlit.s3.eu-west-2.amazonaws.com/titanic-train.csv"  
st.session_state['df'] = get_data(url_s3)  # Cargamos los datos y los almacenamos en session_state

# Página principal: descripción de los datos
def page_1():
 
    st.subheader("🚢 Data description")  # Subtítulo de la sección
    
    # Mostramos tabla de descripción HTML
    descr = st.markdown(open(r"./html_table_description.html").read(), unsafe_allow_html = True)
    
    # Expandible con el DataFrame completo
    with st.expander("Dataframe"):
        st.write(st.session_state['df'].shape)  # Dimensión del DataFrame
        st.write(st.session_state['df'])        # Contenido del DataFrame
        
    # Expandible con resumen estadístico
    with st.expander("Describe()"):
        st.write(st.session_state['df'].describe())  # Estadísticas descriptivas

        
def page_2():

    # Si el DataFrame filtrado está vacío, se copia el original
    if st.session_state['df_fil'].empty:
        st.session_state['df_fil'] = copy.copy(st.session_state['df'])

    # Subtítulo de la sección
    st.subheader("📈 Data analytics")
    
    # Se crean dos columnas para organizar los controles y el gráfico
    col_plot_1, col_plot_2 = st.columns([5,1])
    
    with col_plot_1:
        # Contenedor vacío para luego insertar el gráfico
        fig_plot = st.empty()
        
    with col_plot_2:
        # Selector del tipo de gráfico
        plot_type = st.selectbox(
            "Type of plot",
            options = ['Bar', 'Pie', 'Scatter', 'Heatmap', 'Treemap']
            )
        
        # Inicialización de variables para las selecciones
        var1, var2, var3, num_var, color_var = None, None, None, None, None

        # Variable principal para agrupar (por ejemplo, categoría)
        var1 = st.selectbox(
            "1st variable",
            options = st.session_state['df_fil'].columns,
            )
                    
        # Variable numérica a graficar
        num_var = st.selectbox(
            "Numeric variable",
            options = ['count', 'Fare', 'Age', 'SibSp', 'Parch']
            )
        
        # Si el tipo de gráfico lo permite, se selecciona una variable de color
        if plot_type in ['Bar', 'Scatter', 'Treemap']:
            color_var = st.selectbox(
                "color variable",
                options = st.session_state['df_fil'].columns,
                )
        
        # Si el tipo de gráfico requiere una segunda variable
        if plot_type in ['Scatter', 'Heatmap', 'Treemap']:
            var2 = st.selectbox(
                "2nd variable",
                options = st.session_state['df_fil'].columns,
                )
        
        # Si el tipo de gráfico requiere una tercera variable
        if plot_type in ['Treemap']:
            var3 = st.selectbox(
                "3rd variable",
                options = st.session_state['df_fil'].columns,
                )
                       
    # Sección expandible con los filtros del DataFrame
    with st.expander("Filters"):
    
        # Formulario para aplicar filtros
        with st.form(key = "filter_form"):
        
            # Columnas para organizar los filtros
            col_fil_1, col_fil_2 = st.columns([1,1])
            
            with col_fil_1:
                # Filtro por supervivencia
                surv_values = get_values("Survived")
                sel_surv = st.multiselect(
                    'Survived',
                    options = surv_values,
                    help = "Survival: 0 = No, 1 = Yes",
                    default = surv_values,
                    key = "Survived",
                    )
                    
                # Filtro por clase del pasajero
                pclass_values = get_values("Pclass")
                sel_pclass = st.multiselect(
                    'Pclass',
                    options = pclass_values,
                    help = "",
                    default = pclass_values,
                    key = "Pclass",
                    )
                    
                # Filtro por sexo
                sex_values = get_values("Sex") 
                sel_sex = st.multiselect(
                    'Sex',
                    options = sex_values,
                    default = sex_values,
                    key = "Sex",
                    )
                
                # Filtro por puerto de embarque
                embark_values = get_values("Embarked")
                sel_embark = st.multiselect(
                    'Embarked',
                    options = embark_values,
                    default = embark_values,
                    key = "Embarked",
                    )
                                
            with col_fil_2:
                # Filtro por rango de edad
                age_values = get_values("Age")
                sel_age = st.slider(
                        'Age',
                        min_value = min(age_values),
                        max_value = max(age_values),
                        value = [min(age_values), max(age_values)],
                        help = "Age in years",
                        key = "Age",
                    )
                
                # Filtro por número de hermanos o esposos a bordo
                sibsp_values = get_values("SibSp")
                sel_sibsp = st.slider(
                        'SibSp',
                        min_value = min(sibsp_values),
                        max_value = max(sibsp_values),
                        value = [min(sibsp_values), max(sibsp_values)],
                        help = "n of siblings / spouses aboard the Titanic",
                        key = "SibSp",
                    )
                
                # Filtro por número de padres o hijos a bordo
                parch_values = get_values("Parch")
                sel_parch = st.slider(
                        'Parch',
                        min_value = min(parch_values),
                        max_value = max(parch_values),
                        value = [min(parch_values), max(parch_values)],
                        help = "n of parents / children aboard the Titanic",
                        key = "Parch",
                    )
                
                # Filtro por tarifa pagada
                fare_values = get_values("Fare")
                sel_fare = st.slider(
                        'Fare',
                        min_value = min(fare_values),
                        max_value = max(fare_values),
                        value = [min(fare_values), max(fare_values)],
                        help = "Passenger fare",
                        key = "Fare",
                    )

                # Botón para enviar el formulario y aplicar filtros
                submit = st.form_submit_button("Update")
                                
        # Si se hace clic en el botón, se actualiza el DataFrame filtrado
        if submit:
            update_df()    
    
    # Genera la figura según las selecciones realizadas
    fig = generate_plot(var1, var2, var3, color_var, num_var, plot_type)
    
    # Muestra el gráfico en pantalla
    fig_plot.write(fig)

    
# Página 3: Inteligencia Artificial para predicción de supervivencia
def page_3():
    
    st.subheader("🤖 Artificial intelligence")  # Título de la sección
    
    model = get_model()  # Cargamos el modelo previamente entrenado
    
    with st.form("prediction form"):  # Creamos un formulario para introducir datos del pasajero
    
        col_pred_1, col_pred_2, col_pred_3 = st.columns([1,1,1])  # Tres columnas para organizar inputs
    
        # Columna 1: Clase, Edad, Hermanos/Pareja
        with col_pred_1:
            class_input = st.selectbox(  # Selección de clase del pasajero
                    "Class",
                    options = [1,2,3]
                    )
                    
            age_input = st.number_input(  # Edad del pasajero
                    "Age",
                    min_value = 0.0,
                    max_value = 100.0,
                    )
                    
            sibsp_input = st.number_input(  # Número de hermanos/pareja a bordo
                    "Siblings",
                    min_value = 0,
                    max_value = 10,
                    )
        
        # Columna 2: Padres/Hijos, Tarifa
        with col_pred_2:
            parch_input = st.number_input(  # Número de padres/hijos a bordo
                    "Parents/Children",
                    min_value = 0,
                    max_value = 10,
                    )
                    
            fare_input = st.number_input(  # Tarifa pagada por el pasajero
                    "Fare",
                    min_value = 0.0,
                    max_value = 1000.0,
                    )
        
        # Columna 3: Sexo y embarque (binario con toggles)
        with col_pred_3:        
            sex_input = st.toggle(  # Sexo del pasajero (masculino = True)
                    "Sex male",
                    )
                    
            q_input = st.toggle(  # Embarque en Queenstown
                    "Queenstown embarked",
                    )
                    
            s_input = st.toggle(  # Embarque en Southampton
                    "Southhampton embarked",
                    )

            # Botón de envío del formulario
            submit_prediction = st.form_submit_button("Submit prediction")
        
        # Si se hace clic en el botón:
        if submit_prediction:
            
            # Vector de entrada para el modelo
            input_vector = [[
                    class_input,
                    age_input,
                    sibsp_input,
                    parch_input,
                    fare_input,
                    sex_input,
                    q_input,
                    s_input,
                    ]]
            
            # Realiza la predicción
            y_pred = model.predict(input_vector)

            # Muestra el resultado con un mensaje adecuado
            if y_pred:
                st.success("The passenger is likely to survive!")  # Resultado positivo
            else:
                st.error("The passenger is likely to die...")  # Resultado negativo


# Título principal de la aplicación
st.title("Titanic passenger data")    

# Definición del sistema de navegación por páginas
pg = st.navigation(
        {"D&A":  # Sección de análisis de datos
            [
                st.Page(page_1, title="Data description", icon="🚢"),
                st.Page(page_2, title="Data analytics", icon="📈"),
            ], 
        "AI":  # Sección de inteligencia artificial
            [
                st.Page(page_3, title = "Artificial intelligence", icon = "🤖"),
            ]
        }
    )
pg.run()  # Ejecuta la navegación
