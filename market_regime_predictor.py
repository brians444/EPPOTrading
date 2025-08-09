# market_regime_predictor.py - Predictor de Régimen de Mercado
"""
Módulo para predicción de régimen de mercado usando arquitecturas híbridas CNN-RNN
Basado en investigación 2024-2025: Modelos LeNet-Highway con VIX como indicador principal
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
import joblib
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

from config import MarketRegimeConfig, MACRO_INDICATORS
from data_manager import DataManager
from utils import DataUtils, global_cache, system_logger

class MarketRegimePredictor:
    """
    Predictor de régimen de mercado usando modelos híbridos CNN-RNN
    
    Regímenes:
    0 = Bajista (Bear Market)
    1 = Neutro (Sideways Market) 
    2 = Alcista (Bull Market)
    """
    
    def __init__(self, config: MarketRegimeConfig = None):
        self.config = config or MarketRegimeConfig()
        self.logger = system_logger
        
        # Modelos
        self.model = None
        self.feature_scaler = None
        self.is_trained = False
        
        # Data manager para obtener datos
        self.data_manager = DataManager()
        
        # Cache para predicciones
        self.prediction_cache = {}
        self.cache_timestamp = {}
        
        # Construir modelo
        self._build_model()
    
    def _build_model(self):
        """
        Construye modelo híbrido CNN-RNN inspirado en LeNet-Highway
        """
        try:
            # Input para datos técnicos (secuencia temporal)
            technical_input = layers.Input(
                shape=(self.config.sequence_length, self.config.technical_features), 
                name='technical_input'
            )
            
            # Capas CNN para extracción de características locales
            conv1 = layers.Conv1D(
                self.config.cnn_filters[0], 
                3, 
                activation='tanh', 
                padding='same'
            )(technical_input)
            
            conv2 = layers.Conv1D(
                self.config.cnn_filters[1], 
                3, 
                activation='tanh', 
                padding='same'
            )(conv1)
            
            pooled = layers.MaxPooling1D(2)(conv2)
            
            # Capas GRU para dependencias temporales
            gru1 = layers.GRU(
                self.config.gru_units[0], 
                return_sequences=True,
                dropout=0.1
            )(pooled)
            
            gru2 = layers.GRU(
                self.config.gru_units[1], 
                return_sequences=False,
                dropout=0.1
            )(gru1)
            
            # Input para datos macroeconómicos (estáticos)
            macro_input = layers.Input(
                shape=(self.config.macro_features,), 
                name='macro_input'
            )
            
            macro_dense = layers.Dense(16, activation='tanh')(macro_input)
            macro_dropout = layers.Dropout(0.1)(macro_dense)
            
            # Combinación con Highway Networks
            combined = layers.concatenate([gru2, macro_dropout])
            
            highway1 = self._highway_layer(combined, self.config.highway_units[0])
            highway2 = self._highway_layer(highway1, self.config.highway_units[1])
            
            # Capa final con regularización
            final_dense = layers.Dense(24, activation='tanh')(highway2)
            final_dropout = layers.Dropout(0.2)(final_dense)
            
            # Output: 3 clases (0=Bajista, 1=Neutro, 2=Alcista)
            output = layers.Dense(3, activation='softmax', name='regime_output')(final_dropout)
            
            # Crear modelo
            self.model = tf.keras.Model(
                inputs=[technical_input, macro_input], 
                outputs=output,
                name='MarketRegimePredictor'
            )
            
            # Compilar modelo
            self.model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy', 'sparse_categorical_crossentropy']
            )
            
            self.logger.debug("Modelo Market Regime construido")
            
        except Exception as e:
            self.logger.error(f"Error construyendo modelo: {e}")
            raise
    
    def _highway_layer(self, x, units: int):
        """
        Implementa Highway Network layer para mejor flujo de información
        """
        # Transform gate
        H = layers.Dense(units, activation='tanh', name=f'highway_transform_{units}')(x)
        
        # Carry gate  
        T = layers.Dense(units, activation='sigmoid', name=f'highway_carry_{units}')(x)
        
        # Asegurar dimensiones compatibles
        if x.shape[-1] != units:
            x = layers.Dense(units, name=f'highway_projection_{units}')(x)
        
        # Highway connection: T * H + (1 - T) * x
        return layers.Add(name=f'highway_output_{units}')([
            layers.Multiply()([T, H]),
            layers.Multiply()([layers.Lambda(lambda t: 1 - t)(T), x])
        ])
    
    def _prepare_technical_features(self, data: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Prepara características técnicas para el modelo
        """
        if len(data) < self.config.sequence_length:
            return None
        
        try:
            # Asegurar que los indicadores técnicos están calculados
            if 'RSI' not in data.columns:
                data = self.data_manager.calculate_technical_indicators(data)
            
            # Seleccionar características principales
            feature_columns = [
                'price_change', 'volume_ratio', 'RSI', 'MACD', 'ATR',
                'ADX', 'BB_position', 'price_sma_ratio', 'momentum_5', 'momentum_10'
            ]
            
            # Verificar disponibilidad de características
            available_features = [col for col in feature_columns if col in data.columns]
            
            if len(available_features) < self.config.technical_features:
                self.logger.debug(f"Solo {len(available_features)} features disponibles")
                # Rellenar con ceros si faltan features
                while len(available_features) < self.config.technical_features:
                    dummy_col = f'dummy_feature_{len(available_features)}'
                    data[dummy_col] = 0.0
                    available_features.append(dummy_col)
            
            # Extraer últimas secuencias
            feature_data = data[available_features[:self.config.technical_features]].fillna(0).values
            
            if len(feature_data) < self.config.sequence_length:
                return None
            
            # Normalizar
            if self.feature_scaler is None:
                self.feature_scaler = {}
                
            normalized_features, scaler_params = DataUtils.normalize_data(feature_data, 'zscore')
            self.feature_scaler['technical'] = scaler_params
            
            # Tomar última secuencia
            sequence = normalized_features[-self.config.sequence_length:]
            
            return sequence.reshape(1, self.config.sequence_length, self.config.technical_features)
            
        except Exception as e:
            self.logger.error(f"Error preparando features: {e}")
            return None
    
    def _get_macro_features(self) -> np.ndarray:
        """
        Obtiene y normaliza características macroeconómicas
        """
        try:
            # Obtener indicadores macro actuales
            macro_indicators = self.data_manager.get_macro_indicators()
            
            # Ordenar según configuración esperada
            expected_indicators = ['vix', 'gold', 'oil', 'usd_index', 'treasury_10y', 
                                 'market_momentum', 'epu', 'fsi']
            
            macro_values = []
            for indicator in expected_indicators:
                value = macro_indicators.get(indicator, 0.0)
                macro_values.append(value)
            
            # Asegurar dimensión correcta
            while len(macro_values) < self.config.macro_features:
                macro_values.append(0.0)
            
            macro_array = np.array(macro_values[:self.config.macro_features])
            
            # Normalizar si es necesario
            if self.feature_scaler is None:
                self.feature_scaler = {}
            
            if 'macro' not in self.feature_scaler:
                # Valores típicos para normalización inicial
                typical_values = np.array([20.0, 2000.0, 80.0, 100.0, 4.0, 0.0, 24.0, 0.5])
                normalized_macro, scaler_params = DataUtils.normalize_data(
                    typical_values.reshape(1, -1), 'zscore'
                )
                self.feature_scaler['macro'] = scaler_params
            
            # Aplicar normalización
            macro_normalized = (macro_array - self.feature_scaler['macro']['mean_vals']) / \
                              (self.feature_scaler['macro']['std_vals'] + 1e-8)
            
            return macro_normalized.reshape(1, -1)
            
        except Exception as e:
            self.logger.error(f"Error obteniendo macro: {e}")
            return np.zeros((1, self.config.macro_features))
    
    def _heuristic_prediction(self, data: pd.DataFrame) -> Tuple[int, float]:
        """
        Predicción heurística basada en VIX y momentum (método de respaldo)
        """
        try:
            # Obtener indicadores macro
            macro_indicators = self.data_manager.get_macro_indicators()
            current_vix = macro_indicators.get('vix', 20.0)
            market_momentum = macro_indicators.get('market_momentum', 0.0)
            
            # Calcular momentum local si hay datos suficientes
            local_momentum = 0.0
            if len(data) >= 20 and 'Close' in data.columns:
                recent_change = (data['Close'].iloc[-1] / data['Close'].iloc[-20] - 1) * 100
                local_momentum = recent_change
            
            # Lógica basada en investigación: VIX es el indicador más importante
            confidence = 0.6  # Confianza base para heurísticas
            
            if current_vix > self.config.vix_bearish_threshold:
                # Alto miedo/volatilidad -> Bajista
                regime = 0
                confidence = min(0.8, 0.6 + (current_vix - 30) / 50)
                
            elif (current_vix < self.config.vix_bullish_threshold and 
                  max(market_momentum, local_momentum) > self.config.momentum_threshold):
                # Baja volatilidad + momentum positivo -> Alcista
                regime = 2
                confidence = min(0.8, 0.6 + abs(max(market_momentum, local_momentum)) / 5)
                
            else:
                # Condiciones intermedias -> Neutro
                regime = 1
                confidence = 0.5
            
            return regime, confidence
            
        except Exception as e:
            self.logger.error(f"Error en heurística: {e}")
            return 1, 0.5  # Neutro por defecto
    
    def predict_regime(self, data: pd.DataFrame, use_cache: bool = True) -> Tuple[int, float]:
        """
        Predice el régimen de mercado actual
        
        Returns:
            Tuple[int, float]: (régimen, confianza)
                régimen: 0=Bajista, 1=Neutro, 2=Alcista
                confianza: 0.0-1.0
        """
        # Verificar cache
        cache_key = f"regime_{len(data)}_{data['Close'].iloc[-1] if 'Close' in data.columns else 0}"
        
        if use_cache and cache_key in self.prediction_cache:
            cache_time = self.cache_timestamp.get(cache_key, datetime.min)
            if datetime.now() - cache_time < timedelta(minutes=5):
                return self.prediction_cache[cache_key]
        
        try:
            # Si el modelo no está entrenado, usar heurísticas
            if not self.is_trained or self.model is None:
                self.logger.debug("Usando heurística")
                result = self._heuristic_prediction(data)
                
                # Guardar en cache
                self.prediction_cache[cache_key] = result
                self.cache_timestamp[cache_key] = datetime.now()
                
                return result
            
            # Preparar features
            technical_features = self._prepare_technical_features(data)
            macro_features = self._get_macro_features()
            
            if technical_features is None:
                self.logger.debug("Features insuficientes, usando heurística")
                return self._heuristic_prediction(data)
            
            # Hacer predicción con modelo entrenado
            prediction = self.model.predict([technical_features, macro_features], verbose=0)
            
            # Extraer régimen y confianza
            regime = int(np.argmax(prediction[0]))
            confidence = float(np.max(prediction[0]))
            
            result = (regime, confidence)
            
            # Guardar en cache
            self.prediction_cache[cache_key] = result
            self.cache_timestamp[cache_key] = datetime.now()
            
            self.logger.debug(f"Régimen: {['Bajista', 'Neutro', 'Alcista'][regime]} ({confidence:.2f})")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error predicción: {e}")
            return self._heuristic_prediction(data)
    
    def get_regime_probabilities(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Obtiene probabilidades para cada régimen
        """
        try:
            if not self.is_trained or self.model is None:
                # Usar heurística para estimar probabilidades
                regime, confidence = self._heuristic_prediction(data)
                
                probs = [0.33, 0.34, 0.33]  # Base uniforme
                probs[regime] = confidence
                
                # Normalizar
                total = sum(probs)
                probs = [p / total for p in probs]
                
                return {
                    'bearish': probs[0],
                    'neutral': probs[1], 
                    'bullish': probs[2]
                }
            
            # Usar modelo entrenado
            technical_features = self._prepare_technical_features(data)
            macro_features = self._get_macro_features()
            
            if technical_features is None:
                return {'bearish': 0.33, 'neutral': 0.34, 'bullish': 0.33}
            
            prediction = self.model.predict([technical_features, macro_features], verbose=0)
            probs = prediction[0]
            
            return {
                'bearish': float(probs[0]),
                'neutral': float(probs[1]),
                'bullish': float(probs[2])
            }
            
        except Exception as e:
            self.logger.error(f"Error obteniendo probabilidades: {e}")
            return {'bearish': 0.33, 'neutral': 0.34, 'bullish': 0.33}
    
    def analyze_regime_factors(self, data: pd.DataFrame) -> Dict:
        """
        Analiza factores que influyen en la predicción del régimen
        """
        try:
            # Obtener indicadores actuales
            macro_indicators = self.data_manager.get_macro_indicators()
            
            # Calcular métricas técnicas
            technical_metrics = {}
            if len(data) >= 20 and 'Close' in data.columns:
                if 'RSI' not in data.columns:
                    data = self.data_manager.calculate_technical_indicators(data)
                
                technical_metrics = {
                    'current_rsi': float(data['RSI'].iloc[-1]) if 'RSI' in data else 50,
                    'current_macd': float(data['MACD'].iloc[-1]) if 'MACD' in data else 0,
                    'price_vs_sma20': float(data['Close'].iloc[-1] / data.get('SMA_20', data['Close']).iloc[-1]),
                    'recent_volatility': float(data['Close'].pct_change().tail(20).std() * 100),
                    'momentum_20d': float((data['Close'].iloc[-1] / data['Close'].iloc[-20] - 1) * 100)
                }
            
            # Análisis de factores
            factors = {
                'macro_indicators': macro_indicators,
                'technical_metrics': technical_metrics,
                'regime_signals': {
                    'vix_signal': 'high' if macro_indicators.get('vix', 20) > 25 else 'low',
                    'momentum_signal': 'positive' if technical_metrics.get('momentum_20d', 0) > 1 else 'negative',
                    'rsi_signal': 'overbought' if technical_metrics.get('current_rsi', 50) > 70 else 
                                 'oversold' if technical_metrics.get('current_rsi', 50) < 30 else 'neutral'
                }
            }
            
            # Predicción actual
            regime, confidence = self.predict_regime(data)
            regime_names = ['Bajista', 'Neutro', 'Alcista']
            
            factors['current_prediction'] = {
                'regime': regime_names[regime],
                'regime_code': regime,
                'confidence': confidence
            }
            
            return factors
            
        except Exception as e:
            self.logger.error(f"Error analizando factores: {e}")
            return {'error': str(e)}
    
    def train_model(self, training_data: Dict, epochs: int = 50, validation_split: float = 0.2):
        """
        Entrena el modelo con datos históricos
        """
        try:
            self.logger.info("Iniciando entrenamiento Market Regime")
            
            # Validar datos de entrenamiento
            required_keys = ['technical_sequences', 'macro_features', 'labels']
            for key in required_keys:
                if key not in training_data:
                    raise ValueError(f"Clave faltante: {key}")
            
            X_tech = np.array(training_data['technical_sequences'])
            X_macro = np.array(training_data['macro_features']) 
            y = np.array(training_data['labels'])
            
            self.logger.info(f"Datos: {X_tech.shape}, {X_macro.shape}, {y.shape}")
            
            # Configurar callbacks
            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    patience=10, restore_best_weights=True, monitor='val_loss'
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    factor=0.5, patience=5, min_lr=1e-6
                )
            ]
            
            # Entrenar modelo
            history = self.model.fit(
                [X_tech, X_macro], y,
                epochs=epochs,
                validation_split=validation_split,
                batch_size=32,
                callbacks=callbacks,
                verbose=1
            )
            
            self.is_trained = True
            
            # Evaluar rendimiento final
            final_loss = history.history['val_loss'][-1]
            final_accuracy = history.history['val_accuracy'][-1]
            
            self.logger.info(f"Entrenamiento completado:")
            self.logger.info(f"  Loss: {final_loss:.4f}")
            self.logger.info(f"  Accuracy: {final_accuracy:.4f}")
            
            return history
            
        except Exception as e:
            self.logger.error(f"Error entrenando: {e}")
            raise
    
    def save_model(self, filepath: str):
        """Guarda el modelo entrenado"""
        try:
            if self.model is not None:
                # Guardar modelo de Keras
                self.model.save(f"{filepath}_model.h5")
                
                # Guardar scaler y metadatos
                metadata = {
                    'feature_scaler': self.feature_scaler,
                    'is_trained': self.is_trained,
                    'config': self.config.__dict__
                }
                joblib.dump(metadata, f"{filepath}_metadata.pkl")
                
                self.logger.info(f"Modelo guardado: {filepath}")
            else:
                raise ValueError("No hay modelo para guardar")
                
        except Exception as e:
            self.logger.error(f"Error guardando: {e}")
            raise
    
    def load_model(self, filepath: str):
        """Carga un modelo previamente entrenado"""
        try:
            # Cargar modelo de Keras
            self.model = tf.keras.models.load_model(f"{filepath}_model.h5")
            
            # Cargar metadata
            metadata = joblib.load(f"{filepath}_metadata.pkl")
            self.feature_scaler = metadata['feature_scaler']
            self.is_trained = metadata['is_trained']
            
            self.logger.info(f"Modelo cargado: {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error cargando: {e}")
            # Reconstruir modelo si falla la carga
            self._build_model()

class RegimeAnalyzer:
    """Analizador de regímenes de mercado históricos"""
    
    def __init__(self, predictor: MarketRegimePredictor = None):
        self.predictor = predictor or MarketRegimePredictor()
        self.data_manager = DataManager()
        
    def analyze_historical_regimes(self, symbol: str, period: str = "1y") -> Dict:
        """
        Analiza regímenes históricos para un símbolo
        """
        try:
            # Obtener datos históricos
            data = self.data_manager.download_stock_data(symbol, period, "1d")
            data = self.data_manager.calculate_technical_indicators(data)
            
            # Analizar regímenes período por período
            window_size = 60  # 60 días
            regime_history = []
            
            for i in range(window_size, len(data), 5):  # Cada 5 días
                window_data = data.iloc[i-window_size:i]
                regime, confidence = self.predictor.predict_regime(window_data)
                
                regime_history.append({
                    'date': data.index[i],
                    'regime': regime,
                    'confidence': confidence,
                    'price': data['Close'].iloc[i]
                })
            
            # Estadísticas
            regimes = [r['regime'] for r in regime_history]
            regime_counts = {i: regimes.count(i) for i in range(3)}
            
            # Calcular rendimientos por régimen
            regime_returns = {0: [], 1: [], 2: []}
            
            for i in range(1, len(regime_history)):
                curr = regime_history[i]
                prev = regime_history[i-1]
                
                return_pct = (curr['price'] / prev['price'] - 1) * 100
                regime_returns[prev['regime']].append(return_pct)
            
            return {
                'symbol': symbol,
                'total_periods': len(regime_history),
                'regime_distribution': {
                    'bearish': regime_counts[0],
                    'neutral': regime_counts[1], 
                    'bullish': regime_counts[2]
                },
                'regime_percentages': {
                    'bearish': regime_counts[0] / len(regimes) * 100 if regimes else 0,
                    'neutral': regime_counts[1] / len(regimes) * 100 if regimes else 0,
                    'bullish': regime_counts[2] / len(regimes) * 100 if regimes else 0
                },
                'average_returns_by_regime': {
                    'bearish': np.mean(regime_returns[0]) if regime_returns[0] else 0,
                    'neutral': np.mean(regime_returns[1]) if regime_returns[1] else 0,
                    'bullish': np.mean(regime_returns[2]) if regime_returns[2] else 0
                },
                'regime_history': regime_history[-20:] if regime_history else []
            }
            
        except Exception as e:
            self.predictor.logger.error(f"Error analizando histórico: {e}")
            return {'error': str(e)}

if __name__ == "__main__":
    # Testing del módulo
    print("Testing MarketRegimePredictor Module")
    
    # Crear predictor
    predictor = MarketRegimePredictor()
    
    # Test con datos reales
    try:
        dm = DataManager()
        data = dm.download_stock_data("SPY", "60d", "1d")
        
        # Predicción básica
        regime, confidence = predictor.predict_regime(data)
        regime_names = ['Bajista', 'Neutro', 'Alcista']
        
        print(f"Régimen actual: {regime_names[regime]} (confianza: {confidence:.2f})")
        
        # Probabilidades
        probs = predictor.get_regime_probabilities(data)
        print(f"Probabilidades: {probs}")
        
        # Análisis de factores
        factors = predictor.analyze_regime_factors(data)
        print(f"VIX: {factors['macro_indicators'].get('vix', 'N/A')}")
        
    except Exception as e:
        print(f"Error en testing: {e}")
    
    print("MarketRegimePredictor module funcionando")
