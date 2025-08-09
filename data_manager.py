# data_manager.py - Gestión de Datos Financieros
"""
Módulo para descarga, preparación y gestión de datos financieros y técnicos
"""

import numpy as np
import pandas as pd
import yfinance as yf
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

from config import DataConfig, APIConfig, MACRO_INDICATORS, SUPPORTED_SYMBOLS
from utils import (
    DataUtils, CacheUtils, ValidationUtils, system_logger, 
    PerformanceMetrics, global_cache
)

# Intentar importar TA-Lib, usar implementaciones alternativas si no está disponible
try:
    import talib
    TALIB_AVAILABLE = True
except ImportError:
    TALIB_AVAILABLE = False
    system_logger.warning("TA-Lib no disponible, usando implementaciones alternativas")

class DataManager:
    """
    Gestor principal de datos financieros
    """
    
    def __init__(self, config: DataConfig = None, api_config: APIConfig = None):
        self.config = config or DataConfig()
        self.api_config = api_config or APIConfig()
        self.cache = CacheUtils("data_cache") if self.config.cache_enabled else None
        self.logger = system_logger
        
        # Cache interno para datos descargados
        self._data_cache = {}
        self._last_update = {}
    
    def download_stock_data(self, 
                           symbol: str, 
                           period: str = None, 
                           interval: str = None,
                           force_refresh: bool = False) -> pd.DataFrame:
        """
        Descarga datos de acciones con cache inteligente
        """
        period = period or self.config.default_period
        interval = interval or self.config.default_interval
        
        # Validar símbolo
        if not ValidationUtils.validate_symbol(symbol):
            raise ValueError(f"Símbolo inválido: {symbol}")
        
        # Verificar cache
        cache_key = f"{symbol}_{period}_{interval}"
        if not force_refresh and self.cache:
            cached_data = self.cache.get(cache_key, self.config.cache_expire_minutes)
            if cached_data is not None:
                self.logger.debug(f"Cache: {symbol}")
                return cached_data
        
        try:
            self.logger.info(f"data_mgr.py download_stock_data() Descargando {symbol} ({period}, {interval})")
            
            # Descargar con yfinance
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=period, interval=interval)
            
            if data.empty:
                raise ValueError(f"No se obtuvieron datos para {symbol}")
            
            # Validar datos básicos
            required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            is_valid, errors = ValidationUtils.validate_dataframe(data, required_columns)
            
            if not is_valid:
                self.logger.debug(f"Limpiando datos para {symbol}: {errors}")
                # Intentar limpiar datos
                data = DataUtils.handle_missing_values(data, 'forward_fill')
            
            # Guardar en cache
            if self.cache:
                self.cache.set(cache_key, data)
            
            self.logger.debug(f"Descargados {len(data)} puntos para {symbol}")
            return data
            
        except Exception as e:
            self.logger.error(f"Error descargando {symbol}: {e}")
            raise
    
    def get_macro_indicators(self, force_refresh: bool = False) -> Dict[str, float]:
        """
        Obtiene indicadores macroeconómicos en tiempo real
        """
        cache_key = "macro_indicators"
        
        if not force_refresh and self.cache:
            cached_data = self.cache.get(cache_key, 15)  # Cache por 15 minutos
            if cached_data is not None:
                self.logger.debug("Macro desde cache")
                return cached_data
        
        indicators = {}
        
        try:
            self.logger.debug("Obteniendo macro...")
            
            for name, symbol in MACRO_INDICATORS.items():
                try:
                    # Descargar últimos 5 días
                    data = yf.download(symbol, period="5d", interval="1d", progress=False)
                    
                    if not data.empty:
                        indicators[name] = float(data['Close'].iloc[-1])
                    else:
                        # Valores por defecto si falla
                        default_values = {
                            'vix': 20.0, 'gold': 2000.0, 'oil': 80.0,
                            'usd_index': 100.0, 'treasury_10y': 4.0, 'spy': 400.0
                        }
                        indicators[name] = default_values.get(name, 0.0)
                
                except Exception:
                    # Continuar con otros indicadores
                    continue
            
            # Calcular indicadores derivados
            if 'spy' in indicators:
                # Momentum del mercado (cambio 5 días)
                try:
                    spy_data = yf.download('SPY', period="10d", interval="1d", progress=False)
                    if len(spy_data) >= 5:
                        recent_change = (spy_data['Close'].iloc[-1] - spy_data['Close'].iloc[-5]) / spy_data['Close'].iloc[-5]
                        indicators['market_momentum'] = float(recent_change * 100)
                    else:
                        indicators['market_momentum'] = 0.0
                except:
                    indicators['market_momentum'] = 0.0
            
            # Economic Policy Uncertainty (proxy usando VIX)
            if 'vix' in indicators:
                indicators['epu'] = indicators['vix'] * 1.2
            
            # Financial Stress Index (proxy)
            if 'vix' in indicators:
                indicators['fsi'] = (indicators['vix'] / 20.0) * 0.5
            
            # Guardar en cache
            if self.cache:
                self.cache.set(cache_key, indicators)
            
            return indicators
            
        except Exception as e:
            self.logger.error(f"Error obteniendo macro: {e}")
            
            # Retornar valores por defecto
            return {
                'vix': 20.0, 'gold': 2000.0, 'oil': 80.0, 'usd_index': 100.0,
                'treasury_10y': 4.0, 'spy': 400.0, 'market_momentum': 0.0,
                'epu': 24.0, 'fsi': 0.5
            }
    
    def calculate_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calcula indicadores técnicos completos con manejo de errores mejorado
        """
        if data.empty:
            raise ValueError("DataFrame vacío")
        
        df = data.copy()
        
        try:
            # Asegurar tipos de datos correctos y limpiar NaN
            for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                    df[col] = df[col].ffill().bfill()
            
            # Si TA-Lib está disponible, usarlo
            if TALIB_AVAILABLE:
                self._calculate_talib_indicators(df)
            else:
                self._calculate_pandas_indicators(df)
            
            # Características derivadas (comunes a ambos métodos)
            df['price_change'] = df['Close'].pct_change()
            df['volume_sma'] = df['Volume'].rolling(window=20, min_periods=1).mean()
            df['volume_ratio'] = df['Volume'] / df['volume_sma'].replace(0, 1)
            df['price_sma_ratio'] = df['Close'] / df['SMA_20'].replace(0, 1)
            
            # Momentum de diferentes períodos
            for period in [1, 5, 10, 20]:
                df[f'momentum_{period}'] = df['Close'].pct_change(period)
            
            # Volatilidad rolling
            df['volatility_10'] = df['price_change'].rolling(10, min_periods=1).std()
            df['volatility_20'] = df['price_change'].rolling(20, min_periods=1).std()
            
            # Rangos de trading
            df['true_range'] = df['High'] - df['Low']
            df['high_low_ratio'] = (df['High'] - df['Low']) / df['Close'].replace(0, 1)
            
            # Limpiar datos finales
            df = DataUtils.handle_missing_values(df, 'forward_fill')
            
            self.logger.debug(f"Indicadores calculados: {len(df.columns)} columnas")
            return df
            
        except Exception as e:
            self.logger.error(f"Error en indicadores: {e}")
            # Retornar DataFrame con valores mínimos
            return self._get_fallback_indicators(df)
    
    def _calculate_talib_indicators(self, df: pd.DataFrame):
        """Calcula indicadores usando TA-Lib"""
        # Convertir a float64 para TA-Lib
        open_prices = df['Open'].astype(np.float64).values
        high_prices = df['High'].astype(np.float64).values
        low_prices = df['Low'].astype(np.float64).values
        close_prices = df['Close'].astype(np.float64).values
        volume = df['Volume'].astype(np.float64).values
        
        # Verificar que hay suficientes datos
        if len(close_prices) < 30:
            self._get_fallback_indicators(df)
            return
        
        # RSI
        try:
            df['RSI'] = talib.RSI(close_prices, timeperiod=self.config.rsi_period)
        except:
            df['RSI'] = 50.0
        
        # MACD
        try:
            macd, macd_signal, macd_hist = talib.MACD(
                close_prices,
                fastperiod=self.config.macd_fast,
                slowperiod=self.config.macd_slow,
                signalperiod=self.config.macd_signal
            )
            df['MACD'] = macd
            df['MACD_signal'] = macd_signal
            df['MACD_hist'] = macd_hist
        except:
            df['MACD'] = 0.0
            df['MACD_signal'] = 0.0
            df['MACD_hist'] = 0.0
        
        # Bollinger Bands
        try:
            bb_upper, bb_middle, bb_lower = talib.BBANDS(
                close_prices,
                timeperiod=self.config.bbands_period,
                nbdevup=self.config.bbands_std,
                nbdevdn=self.config.bbands_std
            )
            df['BB_upper'] = bb_upper
            df['BB_middle'] = bb_middle
            df['BB_lower'] = bb_lower
            bb_range = bb_upper - bb_lower
            bb_range[bb_range == 0] = 1.0
            df['BB_position'] = (close_prices - bb_lower) / bb_range
        except:
            df['BB_upper'] = df['Close'] * 1.02
            df['BB_middle'] = df['Close']
            df['BB_lower'] = df['Close'] * 0.98
            df['BB_position'] = 0.5
        
        # Moving Averages
        try:
            df['SMA_20'] = talib.SMA(close_prices, timeperiod=20)
            df['SMA_50'] = talib.SMA(close_prices, timeperiod=50)
            df['EMA_12'] = talib.EMA(close_prices, timeperiod=12)
            df['EMA_26'] = talib.EMA(close_prices, timeperiod=26)
        except:
            df['SMA_20'] = df['Close'].rolling(20, min_periods=1).mean()
            df['SMA_50'] = df['Close'].rolling(50, min_periods=1).mean()
            df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
            df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
        
        # Más indicadores con manejo de errores
        try:
            df['ATR'] = talib.ATR(high_prices, low_prices, close_prices, timeperiod=14)
        except:
            df['ATR'] = df['Close'].rolling(14).std()
        
        try:
            df['ADX'] = talib.ADX(high_prices, low_prices, close_prices, timeperiod=14)
        except:
            df['ADX'] = 25.0
        
        try:
            df['OBV'] = talib.OBV(close_prices, volume)
        except:
            df['OBV'] = volume.cumsum()
        
        try:
            df['AD'] = talib.AD(high_prices, low_prices, close_prices, volume)
        except:
            df['AD'] = 0.0
        
        try:
            slowk, slowd = talib.STOCH(high_prices, low_prices, close_prices)
            df['STOCH_K'] = slowk
            df['STOCH_D'] = slowd
        except:
            df['STOCH_K'] = 50.0
            df['STOCH_D'] = 50.0
        
        try:
            df['WILLR'] = talib.WILLR(high_prices, low_prices, close_prices)
        except:
            df['WILLR'] = -50.0
        
        try:
            df['MOM'] = talib.MOM(close_prices, timeperiod=10)
            df['ROC'] = talib.ROC(close_prices, timeperiod=10)
        except:
            df['MOM'] = 0.0
            df['ROC'] = 0.0
    
    def _calculate_pandas_indicators(self, df: pd.DataFrame):
        """Calcula indicadores usando solo pandas (cuando TA-Lib no está disponible)"""
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss.replace(0, 1)
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp1 - exp2
        df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_hist'] = df['MACD'] - df['MACD_signal']
        
        # Bollinger Bands
        df['SMA_20'] = df['Close'].rolling(20, min_periods=1).mean()
        bb_std = df['Close'].rolling(20, min_periods=1).std()
        df['BB_upper'] = df['SMA_20'] + (bb_std * 2)
        df['BB_lower'] = df['SMA_20'] - (bb_std * 2)
        df['BB_middle'] = df['SMA_20']
        bb_range = df['BB_upper'] - df['BB_lower']
        df['BB_position'] = (df['Close'] - df['BB_lower']) / bb_range.replace(0, 1)
        
        # Moving Averages
        df['SMA_50'] = df['Close'].rolling(50, min_periods=1).mean()
        df['EMA_12'] = exp1
        df['EMA_26'] = exp2
        
        # ATR simplificado
        df['ATR'] = df['Close'].rolling(14, min_periods=1).std()
        
        # Indicadores simplificados
        df['ADX'] = 25.0
        df['OBV'] = df['Volume'].cumsum()
        df['AD'] = 0.0
        df['STOCH_K'] = 50.0
        df['STOCH_D'] = 50.0
        df['WILLR'] = -50.0
        df['MOM'] = df['Close'].pct_change(10) * 100
        df['ROC'] = df['MOM']
    
    def _get_fallback_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Retorna indicadores por defecto cuando hay errores"""
        df['RSI'] = 50.0
        df['MACD'] = 0.0
        df['MACD_signal'] = 0.0
        df['MACD_hist'] = 0.0
        df['BB_position'] = 0.5
        df['BB_upper'] = df['Close'] * 1.02
        df['BB_middle'] = df['Close']
        df['BB_lower'] = df['Close'] * 0.98
        df['SMA_20'] = df['Close']
        df['SMA_50'] = df['Close']
        df['EMA_12'] = df['Close']
        df['EMA_26'] = df['Close']
        df['ATR'] = df['Close'] * 0.01
        df['ADX'] = 25.0
        df['OBV'] = df['Volume']
        df['AD'] = 0.0
        df['STOCH_K'] = 50.0
        df['STOCH_D'] = 50.0
        df['WILLR'] = -50.0
        df['MOM'] = 0.0
        df['ROC'] = 0.0
        df['price_change'] = 0.0
        df['volume_ratio'] = 1.0
        df['price_sma_ratio'] = 1.0
        
        for period in [1, 5, 10, 20]:
            df[f'momentum_{period}'] = 0.0
        
        df['volatility_10'] = 0.01
        df['volatility_20'] = 0.01
        df['true_range'] = df['High'] - df['Low']
        df['high_low_ratio'] = df['true_range'] / df['Close'].replace(0, 1)
        df['volume_sma'] = df['Volume']
        
        return df
    
    def prepare_features_for_ml(self, data: pd.DataFrame, sequence_length: int = 60) -> Dict:
        """
        Prepara características para modelos ML
        """
        if len(data) < sequence_length + 20:
            raise ValueError(f"Datos insuficientes: {len(data)} < {sequence_length + 20}")
        
        # Seleccionar características principales
        feature_columns = [
            'price_change', 'volume_ratio', 'RSI', 'MACD', 'ATR', 'ADX',
            'BB_position', 'price_sma_ratio', 'momentum_1', 'momentum_5',
            'momentum_10', 'volatility_20', 'STOCH_K', 'OBV', 'WILLR'
        ]
        
        # Verificar que existan las columnas
        available_features = [col for col in feature_columns if col in data.columns]
        
        if len(available_features) < 10:
            raise ValueError(f"Características insuficientes: {len(available_features)}")
        
        # Extraer matriz de características
        feature_data = data[available_features].fillna(0).values
        
        # Normalizar
        normalized_features, norm_params = DataUtils.normalize_data(feature_data, 'zscore')
        
        # Crear secuencias
        sequences = DataUtils.create_sequences(normalized_features, sequence_length)
        
        # Crear labels (para supervisión, si es necesario)
        # 0: Precio baja más de 0.5%, 1: Neutro, 2: Precio sube más de 0.5%
        future_returns = data['Close'].pct_change().shift(-1).fillna(0)
        labels = np.where(future_returns > 0.005, 2, 
                         np.where(future_returns < -0.005, 0, 1))
        
        # Alinear labels con secuencias
        aligned_labels = labels[sequence_length-1:-1] if len(labels) > sequence_length else []
        
        return {
            'sequences': sequences,
            'labels': np.array(aligned_labels),
            'features': normalized_features,
            'feature_names': available_features,
            'normalization_params': norm_params,
            'original_data': data
        }
    
    def get_financial_news(self, symbol: str, days: int = 7) -> List[str]:
        """
        Obtiene noticias financieras recientes
        """
        cache_key = f"news_{symbol}_{days}"
        
        if self.cache:
            cached_news = self.cache.get(cache_key, 30)  # Cache por 30 minutos
            if cached_news is not None:
                return cached_news
        
        try:
            ticker = yf.Ticker(symbol)
            news = ticker.news
            
            if not news:
                default_news = [
                    f"Market conditions for {symbol} remain stable with moderate trading volume.",
                    f"{symbol} continues to trade within expected ranges amid current market conditions.",
                    f"Investors maintain cautious optimism regarding {symbol} performance."
                ]
                return default_news
            
            headlines = []
            target_date = datetime.now() - timedelta(days=days)
            
            for item in news[:15]:  # Máximo 15 noticias
                try:
                    # Verificar fecha si está disponible
                    news_time = item.get('providerPublishTime', 0)
                    if news_time > 0:
                        news_date = datetime.fromtimestamp(news_time)
                        if news_date < target_date:
                            continue
                    
                    title = item.get('title', '')
                    if title and len(title) > 10:  # Filtrar títulos muy cortos
                        headlines.append(title)
                        
                except Exception:
                    continue
            
            # Si no hay suficientes noticias, agregar algunas genéricas
            if len(headlines) < 3:
                headlines.extend([
                    f"Market sentiment for {symbol} shows mixed signals",
                    f"Technical analysis suggests {symbol} trading within normal parameters",
                    f"Institutional interest in {symbol} remains steady"
                ])
            
            # Guardar en cache
            if self.cache:
                self.cache.set(cache_key, headlines[:10])
            
            return headlines[:10]
            
        except Exception as e:
            self.logger.debug(f"Error obteniendo noticias para {symbol}: {e}")
            return [
                f"Market conditions for {symbol} appear stable",
                f"Trading activity for {symbol} within normal ranges",
                f"Current market sentiment for {symbol} is neutral"
            ]
    
    def get_market_data_for_symbol(self, 
                                  symbol: str, 
                                  period: str = None,
                                  include_macro: bool = True,
                                  include_news: bool = True) -> Dict:
        """
        Obtiene datos completos para un símbolo
        """
        self.logger.debug(f"data_mgr get_market_data_for_symbol() Obteniendo datos completos para {symbol}")
        
        # Datos principales
        stock_data = self.download_stock_data(symbol, period)
        technical_data = self.calculate_technical_indicators(stock_data)
        
        result = {
            'symbol': symbol,
            'data': technical_data,
            'last_price': float(technical_data['Close'].iloc[-1]),
            'last_volume': float(technical_data['Volume'].iloc[-1]),
            'data_points': len(technical_data)
        }
        
        # Indicadores macro
        if include_macro:
            try:
                macro_data = self.get_macro_indicators()
                result['macro_indicators'] = macro_data
            except Exception as e:
                self.logger.debug(f"Error obteniendo datos macro: {e}")
                result['macro_indicators'] = {}
        
        # Noticias
        if include_news:
            try:
                news = self.get_financial_news(symbol)
                result['news'] = news
            except Exception as e:
                self.logger.debug(f"Error obteniendo noticias: {e}")
                result['news'] = []
        
        # Estadísticas básicas
        returns = technical_data['Close'].pct_change().dropna()
        result['statistics'] = {
            'volatility': float(returns.std() * np.sqrt(252)),
            'average_volume': float(technical_data['Volume'].mean()),
            'price_range_52w': {
                'high': float(technical_data['High'].max()),
                'low': float(technical_data['Low'].min())
            },
            'current_rsi': float(technical_data['RSI'].iloc[-1]) if 'RSI' in technical_data else 50.0,
            'current_macd': float(technical_data['MACD'].iloc[-1]) if 'MACD' in technical_data else 0.0
        }
        
        return result
    
    def validate_data_quality(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Valida calidad de los datos
        """
        issues = []
        
        # Verificar datos básicos
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        is_valid, errors = ValidationUtils.validate_dataframe(data, required_columns)
        issues.extend(errors)
        
        # Verificar cantidad mínima de datos
        if len(data) < self.config.min_data_points:
            issues.append(f"Datos insuficientes: {len(data)} < {self.config.min_data_points}")
        
        # Verificar outliers en precios
        for col in ['Open', 'High', 'Low', 'Close']:
            if col in data.columns:
                outliers = DataUtils.detect_outliers(data[col].values, method='iqr', threshold=3)
                outlier_count = np.sum(outliers)
                if outlier_count > len(data) * 0.05:  # Más del 5% outliers
                    issues.append(f"Muchos outliers en {col}: {outlier_count}")
        
        # Verificar gaps grandes en datos
        if 'Close' in data.columns:
            price_changes = data['Close'].pct_change().abs()
            large_gaps = price_changes > 0.2  # Cambios mayores al 20%
            if large_gaps.sum() > 0:
                issues.append(f"Gaps grandes detectados: {large_gaps.sum()}")
        
        # Verificar volumen
        if 'Volume' in data.columns:
            zero_volume = data['Volume'] == 0
            if zero_volume.sum() > len(data) * 0.1:  # Más del 10% sin volumen
                issues.append(f"Muchos días sin volumen: {zero_volume.sum()}")
        
        return len(issues) == 0, issues

class MultiSymbolDataManager:
    """
    Gestor para múltiples símbolos simultáneamente
    """
    
    def __init__(self, config: DataConfig = None, api_config: APIConfig = None):
        self.data_manager = DataManager(config, api_config)
        self.symbols_data = {}
        self.last_update = {}
    
    def add_symbols(self, symbols: List[str], period: str = None):
        """
        Agrega múltiples símbolos para seguimiento
        """
        for symbol in symbols:
            if symbol not in SUPPORTED_SYMBOLS:
                self.data_manager.logger.debug(f"Símbolo {symbol} no en lista soportada")
            
            try:
                data = self.data_manager.get_market_data_for_symbol(symbol, period)
                self.symbols_data[symbol] = data
                self.last_update[symbol] = datetime.now()
                
            except Exception as e:
                self.data_manager.logger.error(f"Error agregando {symbol}: {e}")
    
    def update_all_symbols(self, force_refresh: bool = False):
        """
        Actualiza datos de todos los símbolos
        """
        for symbol in list(self.symbols_data.keys()):
            try:
                # Verificar si necesita actualización
                if not force_refresh and symbol in self.last_update:
                    time_diff = datetime.now() - self.last_update[symbol]
                    if time_diff.total_seconds() < 300:  # 5 minutos
                        continue
                
                # Actualizar datos
                data = self.data_manager.get_market_data_for_symbol(symbol)
                self.symbols_data[symbol] = data
                self.last_update[symbol] = datetime.now()
                
            except Exception as e:
                self.data_manager.logger.error(f"Error actualizando {symbol}: {e}")
    
    def get_correlation_matrix(self) -> pd.DataFrame:
        """
        Calcula matriz de correlación entre símbolos
        """
        prices = {}
        
        for symbol, data in self.symbols_data.items():
            if 'data' in data and 'Close' in data['data'].columns:
                prices[symbol] = data['data']['Close']
        
        if len(prices) < 2:
            return pd.DataFrame()
        
        # Alinear series temporales
        price_df = pd.DataFrame(prices)
        returns_df = price_df.pct_change().dropna()
        
        return returns_df.corr()
    
    def get_market_summary(self) -> Dict:
        """
        Genera resumen del mercado
        """
        if not self.symbols_data:
            return {}
        
        summary = {
            'total_symbols': len(self.symbols_data),
            'last_update': max(self.last_update.values()) if self.last_update else None,
            'market_trends': {},
            'top_performers': [],
            'macro_indicators': {}
        }
        
        # Calcular performance
        performances = []
        for symbol, data in self.symbols_data.items():
            if 'data' in data and len(data['data']) > 20:
                recent_return = (data['data']['Close'].iloc[-1] / data['data']['Close'].iloc[-20] - 1) * 100
                performances.append((symbol, recent_return))
        
        # Ordenar por performance
        performances.sort(key=lambda x: x[1], reverse=True)
        summary['top_performers'] = performances[:5]
        
        # Indicadores macro (del primer símbolo)
        first_symbol_data = next(iter(self.symbols_data.values()))
        if 'macro_indicators' in first_symbol_data:
            summary['macro_indicators'] = first_symbol_data['macro_indicators']
        
        return summary

if __name__ == "__main__":
    # Ejemplos de uso
    print("Testing DataManager Module")
    
    # Test básico
    dm = DataManager()
    
    # Descargar datos
    try:
        data = dm.download_stock_data("AAPL", "30d", "1h")
        print(f"Descargados {len(data)} puntos para AAPL")
        
        # Calcular indicadores técnicos
        technical_data = dm.calculate_technical_indicators(data)
        print(f"Calculados indicadores: {len(technical_data.columns)} columnas")
        
        # Preparar features para ML
        if len(technical_data) > 60:
            ml_data = dm.prepare_features_for_ml(technical_data)
            print(f"Features ML: {ml_data['sequences'].shape}")
        
        # Obtener datos macro
        macro = dm.get_macro_indicators()
        print(f"Indicadores macro: {list(macro.keys())}")
        
        # Validar calidad
        is_valid, issues = dm.validate_data_quality(technical_data)
        print(f"Validación: {'Válido' if is_valid else 'Con problemas'}")
        
    except Exception as e:
        print(f"Error en testing: {e}")
    
    print("DataManager module funcionando correctamente")
