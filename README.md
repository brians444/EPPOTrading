# Enhanced PPO Trading System

Un sistema de trading algorítmico avanzado que utiliza **Proximal Policy Optimization (PPO)** combinado con predicción de régimen de mercado y análisis de sentimiento para trading de corto plazo.

## 🚀 Características Principales

### 🧠 Modelos State-of-Art
- **Market Regime Predictor**: Arquitectura híbrida CNN-RNN que predice si el mercado está alcista, bajista o neutro
- **Sentiment Analyzer**: Combina GPT-4 y FinBERT para análisis de sentimiento de noticias financieras
- **PPO Agent**: Agente de reinforcement learning optimizado para trading

### 📊 Capacidades Avanzadas
- **Multi-timeframe**: Soporta desde 1 minuto hasta 1 día
- **Multi-asset**: Puede operar múltiples activos simultáneamente
- **Real-time data**: Integración con APIs de datos financieros en tiempo real
- **Risk Management**: Gestión de riesgo dinámica con stop-loss adaptativos
- **Performance Analytics**: Métricas detalladas de rendimiento y análisis

### 🔧 Arquitectura Modular
- Diseño completamente modular y reutilizable
- Configuración centralizada y flexible
- Cache inteligente para optimización de performance
- Logging completo y debugging avanzado

## 🛠️ Instalación

### Requisitos Previos
- Python 3.8 o superior
- TA-Lib (para indicadores técnicos)

### Instalación de TA-Lib

**Windows:**
```bash
# Descargar wheel desde: https://www.lfd.uci.edu/~gohlke/pythonlibs/#ta-lib
pip install TA_Lib-0.4.24-cp39-cp39-win_amd64.whl
```

**macOS:**
```bash
brew install ta-lib
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get install build-essential
wget http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz
tar -xzf ta-lib-0.4.0-src.tar.gz
cd ta-lib/
./configure --prefix=/usr
make
sudo make install
```

### Instalación del Sistema

1. **Clonar el repositorio:**
```bash
git clone https://github.com/your-repo/enhanced-ppo-trading
cd enhanced-ppo-trading
```

2. **Crear entorno virtual:**
```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
# o
venv\Scripts\activate  # Windows
```

3. **Instalar dependencias:**
```bash
pip install -r requirements.txt
```

4. **Configurar APIs (Opcional):**
```bash
# Crear archivo .env
cp .env.example .env
# Editar .env con tus API keys
```

## 🔑 Configuración de APIs

Para máximo rendimiento, configura las siguientes APIs (todas opcionales):

### OpenAI API (Para GPT-4 Sentiment Analysis)
```bash
export OPENAI_API_KEY="tu-api-key"
```
- Obtener en: https://platform.openai.com/api-keys
- Costo: ~$0.01-0.03 por análisis

### Alpha Vantage API (Para datos adicionales)
```bash
export ALPHA_VANTAGE_KEY="tu-api-key"
```
- Obtener gratis en: https://www.alphavantage.co/support/#api-key
- Límite gratis: 5 calls/min, 500 calls/día

### FRED API (Para datos macroeconómicos)
```bash
export FRED_KEY="tu-api-key"
```
- Obtener gratis en: https://fred.stlouisfed.org/docs/api/api_key.html

## 🚀 Uso Rápido

### 1. Entrenamiento Básico
```bash
python main.py --symbol AAPL --mode train --episodes 50
```

### 2. Pipeline Completo
```bash
python main.py --symbol TSLA --mode full --episodes 30 --output results/
```

### 3. Solo Análisis de Mercado
```bash
python main.py --symbol SPY --mode analysis
```

### 4. Evaluación de Modelo Existente
```bash
python main.py --symbol AAPL --mode evaluate --model-path models/aapl_model
```

## 📁 Estructura del Proyecto

```
enhanced-ppo-trading/
│
├── config.py                 # Configuración central
├── utils.py                  # Utilidades comunes
├── data_manager.py           # Gestión de datos financieros
├── market_regime_predictor.py # Predictor de régimen de mercado
├── sentiment_analyzer.py     # Análisis de sentimiento
├── ppo_agent.py             # Agente PPO
├── trading_environment.py    # Entorno de trading
├── main.py                  # Aplicación principal
│
├── requirements.txt         # Dependencias
├── README.md               # Documentación
├── config_example.json     # Configuración de ejemplo
├── .env.example           # Variables de entorno
│
├── models/                # Modelos entrenados
├── data_cache/           # Cache de datos
├── results/              # Resultados de ejecución
└── logs/                # Archivos de log
```

## 🔧 Configuración Avanzada

### Archivo de Configuración
Crea un archivo `config.json` personalizado:

```json
{
  "api": {
    "openai_api_key": "tu-key"
  },
  "trading": {
    "initial_balance": 10000,
    "transaction_cost": 0.001,
    "max_position_size": 0.95
  },
  "ppo": {
    "lr_actor": 0.0003,
    "lr_critic": 0.001,
    "buffer_size": 2048
  }
}
```

Usar configuración personalizada:
```bash
python main.py --config config.json --symbol AAPL
```

### Configuración de Logging
```python
import logging
logging.basicConfig(level=logging.INFO)
```

## 📊 Ejemplos de Uso

### 1. Análisis de Mercado Completo
```python
from main import EnhancedTradingSystem

# Inicializar sistema
system = EnhancedTradingSystem()

# Analizar condiciones de mercado
analysis = system.analyze_market_conditions("AAPL")

print(f"Régimen actual: {analysis['regime_analysis']['current_prediction']['regime']}")
print(f"Sentimiento: {analysis['sentiment_analysis']['sentiment_trend']}")
print(f"VIX: {analysis['macro_indicators']['vix']}")
```

### 2. Entrenamiento Personalizado
```python
# Configurar trading para símbolo específico
system.setup_single_asset_trading("TSLA", period="60d", interval="5m")

# Entrenar con parámetros específicos
results = system.train_agent(
    symbol="TSLA",
    episodes=100,
    save_path="models/tesla_model"
)

print(f"Reward promedio: {results['average_reward_last_10']:.2f}")
```

### 3. Evaluación y Backtesting
```python
# Evaluar modelo en datos frescos
evaluation = system.evaluate_agent(
    symbol="TSLA",
    test_period="30d",
    num_episodes=10,
    model_path="models/tesla_model_final"
)

print(f"Return promedio: {evaluation['average_return']:.2%}")
print(f"Alpha vs Buy&Hold: {evaluation['alpha']:.2%}")
print(f"Win Rate: {evaluation['win_rate']:.1%}")
```

### 4. Trading Multi-Asset
```python
# Configurar múltiples activos
symbols = ["AAPL", "MSFT", "GOOGL", "TSLA"]
system.setup_multi_asset_trading(symbols)

# Obtener overview del mercado
overview = system.environment.get_market_overview()
print(f"Portfolio total: ${overview['total_net_worth']:,.2f}")
```

## 📈 Resultados y Performance

### Métricas Reportadas
- **Total Return**: Retorno total del período
- **Alpha**: Retorno adicional vs Buy & Hold
- **Sharpe Ratio**: Retorno ajustado por riesgo
- **Max Drawdown**: Máxima pérdida desde pico
- **Win Rate**: Porcentaje de trades ganadores
- **Calmar Ratio**: Return anual / Max Drawdown

### Benchmarking
El sistema compara automáticamente contra:
- Buy & Hold del activo
- Índice de mercado relevante (SPY)
- Portfolios de riesgo similar

### Visualizaciones
- Gráficos de precio con señales de compra/venta
- Evolución del portfolio value
- Distribución de retornos
- Análisis de drawdowns

## 🧪 Testing y Validación

### Ejecutar Tests
```bash
# Test básico de todos los módulos
python -m pytest tests/

# Test específico de un módulo
python data_manager.py
python ppo_agent.py
```

### Validación de Datos
El sistema incluye validaciones automáticas:
- Consistencia de datos OHLC
- Detección de outliers
- Verificación de volumen
- Calidad de indicadores técnicos

## ⚙️ Optimización de Performance

### Cache Inteligente
- Datos de mercado: 5 minutos
- Análisis de sentimiento: 30 minutos
- Predicciones de régimen: 10 steps

### Optimización GPU
```python
# Verificar disponibilidad de GPU
import tensorflow as tf
print("GPU disponible:", tf.config.list_physical_devices('GPU'))
```

### Paralelización
- Análisis multi-símbolo en paralelo
- Backtesting vectorizado
- Cache distribuido

## 🔍 Troubleshooting

### Problemas Comunes

**1. Error instalando TA-Lib:**
```bash
# Instalar dependencias de compilación primero
sudo apt-get install build-essential
```

**2. Error de memoria en entrenamiento:**
```bash
# Reducir buffer size en configuración
"buffer_size": 1024
```

**3. APIs no funcionan:**
```bash
# Verificar variables de entorno
echo $OPENAI_API_KEY
```

**4. Datos faltantes:**
```bash
# Usar período más largo
python main.py --symbol AAPL --mode train
```

### Logs de Debug
```python
import logging
logging.getLogger('trading_system').setLevel(logging.DEBUG)
```

## 🤝 Contribuciones

1. Fork el proyecto
2. Crea una branch para tu feature (`git checkout -b feature/amazing-feature`)
3. Commit tus cambios (`git commit -m 'Add amazing feature'`)
4. Push a la branch (`git push origin feature/amazing-feature`)
5. Abre un Pull Request

### Guías de Desarrollo
- Seguir PEP 8 para estilo de código
- Agregar tests para nuevas funcionalidades
- Documentar funciones públicas
- Usar type hints

## 📄 Licencia

Este proyecto está bajo la Licencia MIT - ver el archivo [LICENSE](LICENSE) para detalles.

## ⚠️ Disclaimer

Este software es solo para fines educativos e informativos. No constituye asesoramiento financiero. El trading algorítmico conlleva riesgos significativos y puede resultar en pérdidas. Usa bajo tu propio riesgo.

## 📞 Soporte

- **Issues**: Reporta bugs en GitHub Issues
- **Preguntas**: Usa GitHub Discussions
- **Email**: trading-support@example.com

## 🎯 Roadmap

### v2.0 (Próximamente)
- [ ] Soporte para opciones y futuros
- [ ] Integración con Interactive Brokers
- [ ] Dashboard web en tiempo real
- [ ] Estrategias de portfolio optimization
- [ ] Backtesting con datos de orderbook

### v1.5 (En desarrollo)
- [ ] Soporte para criptomonedas
- [ ] Modelos de ensemble avanzados
- [ ] API REST para integración
- [ ] Mobile app para monitoreo

## 🙏 Agradecimientos

- **OpenAI** por GPT-4 API
- **Hugging Face** por modelos FinBERT
- **Yahoo Finance** por datos gratuitos
- **TensorFlow/PyTorch** por frameworks ML
- **TA-Lib** por indicadores técnicos

---

**⭐ Si este proyecto te resulta útil, considera darle una estrella en GitHub!**
