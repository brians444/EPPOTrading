# config.py - Configuración Central del Sistema
"""
Configuración centralizada para el Enhanced PPO Trading System
"""

import os
from dataclasses import dataclass
from typing import Dict, Optional

@dataclass
class APIConfig:
    """Configuración de APIs externas"""    
    openai_api_key: Optional[str] = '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'
    alpha_vantage_key: Optional[str] = 'F1D0IF9K4XQVXKJZ'
    fred_key: Optional[str] = 'c81ac6bf0cdd9aa9f16f65f8f2529bc6'
    polygon_key: Optional[str] = 'FXNugLqiDqZ0hbeXxZAIMpDbe4FJ7F8L'
    
    def __post_init__(self):
        # Cargar desde variables de entorno si no se proporcionan
        self.openai_api_key = self.openai_api_key or os.getenv('OPENAI_API_KEY')
        self.alpha_vantage_key = self.alpha_vantage_key or os.getenv('ALPHA_VANTAGE_KEY')
        self.fred_key = self.fred_key or os.getenv('FRED_KEY')
        self.polygon_key = self.polygon_key or os.getenv('POLYGON_KEY')

@dataclass
class MarketRegimeConfig:
    """Configuración del Market Regime Predictor"""
    # Arquitectura del modelo
    cnn_filters: list = None
    gru_units: list = None
    highway_units: list = None
    
    # Datos de entrenamiento
    sequence_length: int = 60
    technical_features: int = 10
    macro_features: int = 8
    
    # Umbrales heurísticos
    vix_bearish_threshold: float = 30.0
    vix_bullish_threshold: float = 15.0
    momentum_threshold: float = 0.02
    
    def __post_init__(self):
        if self.cnn_filters is None:
            self.cnn_filters = [32, 64]
        if self.gru_units is None:
            self.gru_units = [64, 32]
        if self.highway_units is None:
            self.highway_units = [48, 32]

@dataclass
class SentimentConfig:
    """Configuración del Sentiment Analyzer"""
    # Modelos a usar
    use_gpt4: bool = True
    use_finbert: bool = True
    
    # Pesos para ensemble
    gpt4_weight: float = 0.7
    finbert_weight: float = 0.3
    
    # Parámetros GPT-4
    gpt4_model: str = "gpt-4"
    gpt4_temperature: float = 0.1
    gpt4_max_tokens: int = 10
    
    # Configuración de noticias
    max_news_articles: int = 10
    news_cache_minutes: int = 30
    
    # Umbrales de sentimiento
    positive_threshold: float = 0.6
    negative_threshold: float = 0.4

@dataclass
class PPOConfig:
    """Configuración del PPO Agent"""
    # Arquitectura de redes
    actor_layers: list = None
    critic_layers: list = None
    dropout_rate: float = 0.1
    
    # Hiperparámetros PPO
    gamma: float = 0.99
    lam: float = 0.95  # GAE lambda
    clip_ratio: float = 0.2
    target_kl: float = 0.01
    train_pi_iters: int = 80
    
    # Learning rates
    lr_actor: float = 0.0003
    lr_critic: float = 0.001
    
    # Buffer
    buffer_size: int = 2048
    
    def __post_init__(self):
        if self.actor_layers is None:
            self.actor_layers = [128, 64, 32]
        if self.critic_layers is None:
            self.critic_layers = [128, 64, 32]

@dataclass
class TradingConfig:
    """Configuración del entorno de trading"""
    # Capital y costos
    initial_balance: float = 10000.0
    transaction_cost: float = 0.001  # 0.1%
    max_position_size: float = 0.95  # 95% del capital
    min_shares: int = 100
    
    # Gestión de riesgo
    max_drawdown: float = 0.15  # 15%
    profit_target_min: float = 0.005  # 0.5%
    profit_target_max: float = 0.02   # 2%
    
    # Penalizaciones y recompensas
    transaction_penalty: float = 0.01
    profit_bonus: float = 0.5
    drawdown_penalty: float = 2.0
    overtrading_threshold: float = 0.1
    overtrading_penalty: float = 0.05
    
    # Recompensas por predictores
    regime_bonus: float = 0.05
    sentiment_bonus: float = 0.03

@dataclass
class DataConfig:
    """Configuración de datos"""
    # Parámetros de descarga
    default_period: str = "60d"
    default_interval: str = "5m"
    test_period: str = "14d"
    
    # Indicadores técnicos
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    sma_period: int = 20
    bbands_period: int = 20
    bbands_std: float = 2.0
    atr_period: int = 14
    adx_period: int = 14
    
    # Validación
    min_data_points: int = 100
    
    # Cache
    cache_enabled: bool = True
    cache_expire_minutes: int = 5

@dataclass
class SystemConfig:
    """Configuración completa del sistema"""
    # Configuraciones de módulos
    api: APIConfig = None
    market_regime: MarketRegimeConfig = None
    sentiment: SentimentConfig = None
    ppo: PPOConfig = None
    trading: TradingConfig = None
    data: DataConfig = None
    
    # Configuración general
    verbose: bool = False
    debug: bool = False
    random_seed: int = 42
    
    # Estado del sistema
    state_size: int = 20  # Features totales
    action_size: int = 3  # Hold, Buy, Sell
    
    def __post_init__(self):
        if self.api is None:
            self.api = APIConfig()
        if self.market_regime is None:
            self.market_regime = MarketRegimeConfig()
        if self.sentiment is None:
            self.sentiment = SentimentConfig()
        if self.ppo is None:
            self.ppo = PPOConfig()
        if self.trading is None:
            self.trading = TradingConfig()
        if self.data is None:
            self.data = DataConfig()

# Configuración por defecto global
DEFAULT_CONFIG = SystemConfig()

# Símbolos soportados
SUPPORTED_SYMBOLS = [
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'NFLX',
    'SPY', 'QQQ', 'IWM', 'VTI', 'VOO',
    'BTC-USD', 'ETH-USD', 'ADA-USD', 'DOT-USD'
]

# Indicadores macroeconómicos
MACRO_INDICATORS = {
    'vix': '^VIX',           # Volatility Index
    'gold': 'GC=F',          # Gold Futures
    'oil': 'CL=F',           # Crude Oil WTI
    'usd_index': 'DX-Y.NYB', # US Dollar Index
    'treasury_10y': '^TNX',  # 10-Year Treasury
    'spy': 'SPY'             # S&P 500 ETF para momentum
}

# Configuración de logging simplificada
LOGGING_CONFIG = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'simple': {
            'format': '[%(levelname)s] %(message)s'
        }
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'level': 'INFO',
            'formatter': 'simple'
        }
    },
    'loggers': {
        'trading_system': {
            'level': 'INFO',
            'handlers': ['console'],
            'propagate': False
        }
    }
}

def load_config_from_file(config_path: str) -> SystemConfig:
    """Carga configuración desde archivo JSON o YAML"""
    import json
    
    try:
        with open(config_path, 'r') as f:
            if config_path.endswith('.json'):
                config_dict = json.load(f)
            elif config_path.endswith('.yaml') or config_path.endswith('.yml'):
                import yaml
                config_dict = yaml.safe_load(f)
            else:
                raise ValueError("Formato de archivo no soportado")
        
        return SystemConfig(**config_dict)
    
    except Exception as e:
        print(f"Error cargando configuración: {e}")
        print("Usando configuración por defecto")
        return DEFAULT_CONFIG

def save_config_to_file(config: SystemConfig, config_path: str):
    """Guarda configuración a archivo JSON"""
    import json
    from dataclasses import asdict
    
    try:
        with open(config_path, 'w') as f:
            json.dump(asdict(config), f, indent=2)
        print(f"Configuración guardada en {config_path}")
    except Exception as e:
        print(f"Error guardando configuración: {e}")

def validate_config(config: SystemConfig) -> bool:
    """Valida la configuración del sistema"""
    errors = []
    
    # Validar rangos
    if not 0 < config.trading.transaction_cost < 0.1:
        errors.append("transaction_cost debe estar entre 0 y 0.1")
    
    if not 0 < config.trading.max_position_size <= 1.0:
        errors.append("max_position_size debe estar entre 0 y 1.0")
    
    if not 0 < config.ppo.gamma <= 1.0:
        errors.append("gamma debe estar entre 0 y 1.0")
    
    if not 0 < config.ppo.clip_ratio < 1.0:
        errors.append("clip_ratio debe estar entre 0 y 1.0")
    
    # Validar sentiment weights
    sentiment_total = config.sentiment.gpt4_weight + config.sentiment.finbert_weight
    if abs(sentiment_total - 1.0) > 0.01:
        errors.append("Los pesos de sentiment deben sumar 1.0")
    
    # Validar state_size
    expected_state_size = 20
    if config.state_size != expected_state_size:
        if config.verbose:
            print(f"Ajustando state_size de {config.state_size} a {expected_state_size}")
        config.state_size = expected_state_size
    
    if errors:
        print("Errores de configuración:")
        for error in errors:
            print(f"   - {error}")
        return False
    
    return True

def get_test_config() -> SystemConfig:
    """Configuración optimizada para testing rápido"""
    config = SystemConfig()
    
    # Reducir para testing
    config.ppo.buffer_size = 512
    config.ppo.train_pi_iters = 20
    config.data.default_period = "30d"
    config.data.test_period = "7d"
    config.trading.initial_balance = 5000.0
    
    return config

if __name__ == "__main__":
    # Ejemplo de uso
    config = DEFAULT_CONFIG
    
    print("Configuración del Sistema:")
    print(f"   Capital inicial: ${config.trading.initial_balance:,.2f}")
    print(f"   Costos de transacción: {config.trading.transaction_cost:.3%}")
    print(f"   Buffer PPO: {config.ppo.buffer_size}")
    print(f"   Features totales: {config.state_size}")
    
    # Validar
    is_valid = validate_config(config)
    print(f"   Configuración válida: {'Si' if is_valid else 'No'}")
    
    # Guardar configuración de ejemplo
    save_config_to_file(config, "config_example.json")
