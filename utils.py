# utils.py - Utilidades Comunes
"""
Funciones utilitarias compartidas para el Enhanced PPO Trading System
"""

import numpy as np
import pandas as pd
import logging
import time
import functools
import pickle
import hashlib
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path
import sys

# Configurar logging sin duplicación
class SingletonLogger:
    """Logger singleton para evitar duplicación"""
    _instance = None
    _logger = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._setup_logger()
        return cls._instance
    
    def _setup_logger(self):
        """Configurar logger una sola vez"""
        self._logger = logging.getLogger('trading_system')
        self._logger.setLevel(logging.INFO)
        
        # Limpiar handlers existentes para evitar duplicación
        self._logger.handlers.clear()
        
        # Formato simple y claro
        formatter = logging.Formatter(
            '[%(levelname)s] %(message)s'
        )
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        self._logger.addHandler(console_handler)
        
        # File handler (opcional)
        log_dir = Path('logs')
        log_dir.mkdir(exist_ok=True)
        file_handler = logging.FileHandler(log_dir / 'trading.log')
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            '%(asctime)s [%(levelname)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        self._logger.addHandler(file_handler)
        
        # Evitar propagación para prevenir duplicación
        self._logger.propagate = False
    
    def get_logger(self):
        return self._logger

# Crear instancia global del logger
logger_instance = SingletonLogger()
system_logger = logger_instance.get_logger()

class TimeUtils:
    """Utilidades para manejo de tiempo"""
    
    @staticmethod
    def get_market_time() -> datetime:
        """Obtiene la hora actual del mercado (ET)"""
        try:
            from pytz import timezone
            et = timezone('US/Eastern')
            return datetime.now(et)
        except ImportError:
            return datetime.now()
    
    @staticmethod
    def is_market_hours() -> bool:
        """Verifica si el mercado está abierto"""
        try:
            market_time = TimeUtils.get_market_time()
            
            # Lunes a Viernes, 9:30 AM a 4:00 PM ET
            if market_time.weekday() >= 5:  # Fin de semana
                return False
            
            market_open = market_time.replace(hour=9, minute=30, second=0, microsecond=0)
            market_close = market_time.replace(hour=16, minute=0, second=0, microsecond=0)
            
            return market_open <= market_time <= market_close
        except:
            return False
    
    @staticmethod
    def time_until_market_open() -> timedelta:
        """Tiempo hasta que abra el mercado"""
        try:
            market_time = TimeUtils.get_market_time()
            
            if TimeUtils.is_market_hours():
                return timedelta(0)
            
            # Si es fin de semana, calcular hasta lunes
            days_until_monday = (7 - market_time.weekday()) % 7
            if days_until_monday == 0 and market_time.hour >= 16:
                days_until_monday = 3  # Viernes después de cierre
            
            next_open = market_time.replace(hour=9, minute=30, second=0, microsecond=0)
            next_open += timedelta(days=days_until_monday)
            
            return next_open - market_time
        except:
            return timedelta(hours=1)

class DataUtils:
    """Utilidades para procesamiento de datos"""
    
    @staticmethod
    def normalize_data(data: np.ndarray, method: str = 'minmax') -> Tuple[np.ndarray, Dict]:
        """Normaliza datos y retorna parámetros de normalización"""
        if len(data) == 0:
            return data, {'method': method}
            
        if method == 'minmax':
            min_vals = np.min(data, axis=0)
            max_vals = np.max(data, axis=0)
            
            # Evitar división por cero
            range_vals = max_vals - min_vals
            range_vals[range_vals == 0] = 1
            
            normalized = (data - min_vals) / range_vals
            params = {'min_vals': min_vals, 'max_vals': max_vals, 'method': 'minmax'}
            
        elif method == 'zscore':
            mean_vals = np.mean(data, axis=0)
            std_vals = np.std(data, axis=0)
            
            # Evitar división por cero
            std_vals[std_vals == 0] = 1
            
            normalized = (data - mean_vals) / std_vals
            params = {'mean_vals': mean_vals, 'std_vals': std_vals, 'method': 'zscore'}
            
        else:
            raise ValueError(f"Método de normalización no soportado: {method}")
        
        return normalized, params
    
    @staticmethod
    def denormalize_data(normalized_data: np.ndarray, params: Dict) -> np.ndarray:
        """Desnormaliza datos usando parámetros guardados"""
        if params['method'] == 'minmax':
            return normalized_data * (params['max_vals'] - params['min_vals']) + params['min_vals']
        elif params['method'] == 'zscore':
            return normalized_data * params['std_vals'] + params['mean_vals']
        else:
            raise ValueError(f"Método de desnormalización no soportado: {params['method']}")
    
    @staticmethod
    def create_sequences(data: np.ndarray, sequence_length: int) -> np.ndarray:
        """Crea secuencias para modelos RNN"""
        if len(data) < sequence_length:
            return np.array([])
            
        sequences = []
        for i in range(len(data) - sequence_length + 1):
            sequences.append(data[i:i + sequence_length])
        return np.array(sequences)
    
    @staticmethod
    def handle_missing_values(df: pd.DataFrame, method: str = 'forward_fill') -> pd.DataFrame:
        """Maneja valores faltantes en DataFrame"""
        df_clean = df.copy()
        
        if method == 'forward_fill':
            df_clean = df_clean.ffill()
        elif method == 'backward_fill':
            df_clean = df_clean.bfill()
        elif method == 'interpolate':
            df_clean = df_clean.interpolate()
        elif method == 'drop':
            df_clean = df_clean.dropna()
        elif method == 'mean':
            df_clean = df_clean.fillna(df_clean.mean())
        else:
            # Por defecto, forward fill y luego backward fill
            df_clean = df_clean.ffill().bfill()
        
        # Llenar cualquier NaN restante con 0
        df_clean = df_clean.fillna(0)
        
        return df_clean
    
    @staticmethod
    def detect_outliers(data: np.ndarray, method: str = 'iqr', threshold: float = 1.5) -> np.ndarray:
        """Detecta outliers en los datos"""
        if len(data) == 0:
            return np.array([])
            
        if method == 'iqr':
            Q1 = np.percentile(data, 25)
            Q3 = np.percentile(data, 75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            outliers = (data < lower_bound) | (data > upper_bound)
            
        elif method == 'zscore':
            z_scores = np.abs((data - np.mean(data)) / (np.std(data) + 1e-8))
            outliers = z_scores > threshold
            
        else:
            raise ValueError(f"Método no soportado: {method}")
        
        return outliers

class CacheUtils:
    """Utilidades para cache de datos"""
    
    def __init__(self, cache_dir: str = "cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
    
    def _get_cache_key(self, *args, **kwargs) -> str:
        """Genera clave única para cache"""
        key_string = str(args) + str(sorted(kwargs.items()))
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def get(self, key: str, max_age_minutes: int = 60) -> Optional[Any]:
        """Obtiene dato del cache si es válido"""
        cache_file = self.cache_dir / f"{key}.pkl"
        
        if not cache_file.exists():
            return None
        
        # Verificar edad del archivo
        file_age = time.time() - cache_file.stat().st_mtime
        if file_age > max_age_minutes * 60:
            cache_file.unlink()  # Eliminar cache expirado
            return None
        
        try:
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        except Exception:
            return None
    
    def set(self, key: str, data: Any) -> bool:
        """Guarda dato en cache"""
        cache_file = self.cache_dir / f"{key}.pkl"
        
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(data, f)
            return True
        except Exception:
            return False
    
    def cached_function(self, max_age_minutes: int = 60):
        """Decorador para cachear resultados de funciones"""
        def decorator(func):
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                cache_key = self._get_cache_key(func.__name__, *args, **kwargs)
                
                # Intentar obtener del cache
                cached_result = self.get(cache_key, max_age_minutes)
                if cached_result is not None:
                    return cached_result
                
                # Ejecutar función y cachear resultado
                result = func(*args, **kwargs)
                self.set(cache_key, result)
                return result
            
            return wrapper
        return decorator

class PerformanceMetrics:
    """Calculadora de métricas de performance"""
    
    @staticmethod
    def calculate_returns(prices: np.ndarray) -> np.ndarray:
        """Calcula retornos simples"""
        if len(prices) < 2:
            return np.array([])
        return np.diff(prices) / prices[:-1]
    
    @staticmethod
    def calculate_log_returns(prices: np.ndarray) -> np.ndarray:
        """Calcula retornos logarítmicos"""
        if len(prices) < 2:
            return np.array([])
        return np.diff(np.log(prices))
    
    @staticmethod
    def calculate_sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.02) -> float:
        """Calcula ratio de Sharpe"""
        if len(returns) == 0 or np.std(returns) == 0:
            return 0.0
        
        excess_returns = returns - risk_free_rate / 252  # Daily risk-free rate
        return np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)
    
    @staticmethod
    def calculate_max_drawdown(portfolio_values: np.ndarray) -> Tuple[float, int, int]:
        """Calcula máximo drawdown y su duración"""
        if len(portfolio_values) == 0:
            return 0.0, 0, 0
            
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values - peak) / peak
        
        max_dd = np.min(drawdown)
        max_dd_idx = np.argmin(drawdown)
        
        # Encontrar inicio y fin del drawdown
        peak_idx = np.argmax(peak[:max_dd_idx + 1]) if max_dd_idx > 0 else 0
        
        return max_dd, peak_idx, max_dd_idx
    
    @staticmethod
    def calculate_volatility(returns: np.ndarray, annualize: bool = True) -> float:
        """Calcula volatilidad"""
        if len(returns) == 0:
            return 0.0
            
        vol = np.std(returns)
        if annualize:
            vol *= np.sqrt(252)
        return vol
    
    @staticmethod
    def calculate_var(returns: np.ndarray, confidence: float = 0.05) -> float:
        """Calcula Value at Risk"""
        if len(returns) == 0:
            return 0.0
        return np.percentile(returns, confidence * 100)
    
    @staticmethod
    def calculate_calmar_ratio(returns: np.ndarray, portfolio_values: np.ndarray) -> float:
        """Calcula ratio de Calmar"""
        if len(returns) == 0 or len(portfolio_values) == 0:
            return 0.0
            
        annual_return = np.mean(returns) * 252
        max_dd, _, _ = PerformanceMetrics.calculate_max_drawdown(portfolio_values)
        
        if max_dd == 0:
            return np.inf if annual_return > 0 else 0
        
        return annual_return / abs(max_dd)
    
    @staticmethod
    def generate_performance_report(portfolio_values: np.ndarray, 
                                   benchmark_values: Optional[np.ndarray] = None) -> Dict:
        """Genera reporte completo de performance"""
        if len(portfolio_values) == 0:
            return {}
            
        returns = PerformanceMetrics.calculate_returns(portfolio_values)
        
        report = {
            'total_return': (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[0] if portfolio_values[0] != 0 else 0,
            'annual_return': np.mean(returns) * 252 if len(returns) > 0 else 0,
            'volatility': PerformanceMetrics.calculate_volatility(returns),
            'sharpe_ratio': PerformanceMetrics.calculate_sharpe_ratio(returns),
            'max_drawdown': PerformanceMetrics.calculate_max_drawdown(portfolio_values)[0],
            'calmar_ratio': PerformanceMetrics.calculate_calmar_ratio(returns, portfolio_values),
            'var_5': PerformanceMetrics.calculate_var(returns, 0.05),
            'win_rate': np.sum(returns > 0) / len(returns) if len(returns) > 0 else 0,
            'avg_win': np.mean(returns[returns > 0]) if np.any(returns > 0) else 0,
            'avg_loss': np.mean(returns[returns < 0]) if np.any(returns < 0) else 0,
        }
        
        # Comparación con benchmark si se proporciona
        if benchmark_values is not None and len(benchmark_values) > 0:
            benchmark_returns = PerformanceMetrics.calculate_returns(benchmark_values)
            if len(benchmark_returns) > 0 and np.var(benchmark_returns) > 0:
                report['beta'] = np.cov(returns, benchmark_returns)[0, 1] / np.var(benchmark_returns)
                report['alpha'] = report['annual_return'] - report['beta'] * np.mean(benchmark_returns) * 252
                report['correlation'] = np.corrcoef(returns, benchmark_returns)[0, 1]
        
        return report

class ValidationUtils:
    """Utilidades para validación de datos"""
    
    @staticmethod
    def validate_symbol(symbol: str) -> bool:
        """Valida formato de símbolo"""
        if not symbol or not isinstance(symbol, str):
            return False
        
        # Símbolos básicos: letras mayúsculas, números, guiones
        import re
        pattern = r'^[A-Z0-9.\-]+$'
        return bool(re.match(pattern, symbol.upper()))
    
    @staticmethod
    def validate_date_range(start_date: str, end_date: str) -> bool:
        """Valida rango de fechas"""
        try:
            start = pd.to_datetime(start_date)
            end = pd.to_datetime(end_date)
            
            if start >= end:
                return False
            
            # No más de 5 años de diferencia
            if (end - start).days > 5 * 365:
                return False
            
            return True
        except:
            return False
    
    @staticmethod
    def validate_dataframe(df: pd.DataFrame, required_columns: List[str]) -> Tuple[bool, List[str]]:
        """Valida estructura de DataFrame"""
        errors = []
        
        if df.empty:
            errors.append("DataFrame está vacío")
            return False, errors
        
        # Verificar columnas requeridas
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            errors.append(f"Columnas faltantes: {missing_columns}")
        
        # Verificar datos numéricos
        numeric_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in numeric_columns:
            if col in df.columns:
                if not pd.api.types.is_numeric_dtype(df[col]):
                    errors.append(f"Columna {col} no es numérica")
        
        # Verificar valores negativos en precios
        price_columns = ['Open', 'High', 'Low', 'Close']
        for col in price_columns:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                if (df[col] <= 0).any():
                    errors.append(f"Valores no positivos en {col}")
        
        # Verificar consistencia de precios OHLC
        if all(col in df.columns for col in price_columns):
            invalid_ohlc = (
                (df['High'] < df['Low']) |
                (df['High'] < df['Open']) |
                (df['High'] < df['Close']) |
                (df['Low'] > df['Open']) |
                (df['Low'] > df['Close'])
            )
            if invalid_ohlc.any():
                errors.append("Datos OHLC inconsistentes detectados")
        
        return len(errors) == 0, errors

# Cache global para el sistema
global_cache = CacheUtils()

if __name__ == "__main__":
    # Ejemplos de uso
    print("Testing Utils Module")
    
    # Test TimeUtils
    print(f"Market Hours: {TimeUtils.is_market_hours()}")
    
    # Test DataUtils
    data = np.random.randn(100, 5)
    normalized, params = DataUtils.normalize_data(data, 'minmax')
    print(f"Data normalized: shape {normalized.shape}")
    
    # Test PerformanceMetrics
    portfolio = np.cumprod(1 + np.random.randn(252) * 0.01 + 0.0005)
    metrics = PerformanceMetrics.generate_performance_report(portfolio)
    print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
    
    print("Utils module funcionando correctamente")
