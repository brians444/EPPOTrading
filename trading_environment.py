# trading_environment.py - Entorno de Trading Integrado
"""
Entorno de trading que integra datos, predictores y gestión de riesgo
Implementa gym-style interface para reinforcement learning
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

from config import TradingConfig, SystemConfig
from data_manager import DataManager, MultiSymbolDataManager
from market_regime_predictor import MarketRegimePredictor
from sentiment_analyzer import FinancialSentimentAnalyzer
from utils import PerformanceMetrics, system_logger, ValidationUtils

class TradingEnvironment:
    """
    Entorno de trading completo con predictores integrados
    
    Acciones:
    0 = Hold (mantener)
    1 = Buy (comprar)
    2 = Sell (vender)
    """
    
    def __init__(self,
                 symbol: str,
                 data: pd.DataFrame = None,
                 config: TradingConfig = None,
                 system_config: SystemConfig = None):
        
        self.symbol = symbol
        self.config = config or TradingConfig()
        self.system_config = system_config or SystemConfig()
        self.logger = system_logger
        
        # Validar símbolo
        if not ValidationUtils.validate_symbol(symbol):
            raise ValueError(f"Símbolo inválido: {symbol}")
        
        # Datos de mercado
        self.data = data
        self.data_manager = DataManager()
        
        # Predictores
        self.regime_predictor = MarketRegimePredictor()
        self.sentiment_analyzer = FinancialSentimentAnalyzer()
        
        # Estado del entorno
        self.current_step = 0
        self.max_steps = 0
        
        # Estado del portfolio
        self.initial_balance = self.config.initial_balance
        self.balance = self.initial_balance
        self.shares_held = 0
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance
        
        # Historial de trading
        self.trades = []
        self.portfolio_history = []
        self.action_history = []
        
        # Cache para predictores (performance optimization)
        self.predictor_cache = {}
        self.cache_step_last_update = -1
        self.cache_interval = 10  # Actualizar cada 10 steps
        
        # Métricas de performance
        self.performance_metrics = {}
        
        # Preparar datos si se proporcionan
        if self.data is not None:
            self._prepare_environment()
        
        self.logger.info(f"Env inicializado: {symbol}")
    
    def _prepare_environment(self):
        """
        Prepara el entorno con los datos proporcionados
        """
        try:
            # Validar datos
            is_valid, errors = ValidationUtils.validate_dataframe(
                self.data, ['Open', 'High', 'Low', 'Close', 'Volume']
            )
            
            if not is_valid:
                self.logger.debug(f"Problemas en datos: {errors}")
                # Intentar limpiar datos
                from utils import DataUtils
                self.data = DataUtils.handle_missing_values(self.data)
            
            # Calcular indicadores técnicos si no existen
            required_indicators = ['RSI', 'MACD', 'BB_position', 'SMA_20']
            missing_indicators = [col for col in required_indicators if col not in self.data.columns]
            
            if missing_indicators:
                self.logger.debug(f"Calculando indicadores: {missing_indicators}")
                self.data = self.data_manager.calculate_technical_indicators(self.data)
            
            # Configurar parámetros del entorno
            self.max_steps = len(self.data) - 1
            self.current_step = max(50, len(self.data) // 10)  # Comenzar después de período de warmup
            
            self.logger.debug(f"Env preparado: {len(self.data)} puntos")
            
        except Exception as e:
            self.logger.error(f"Error preparando env: {e}")
            raise
    
    def load_data(self, period: str = "60d", interval: str = "5m"):
        """
        Carga datos para el símbolo
        """
        try:
            self.logger.info(f"Cargando datos: {self.symbol}")
            
            self.data = self.data_manager.download_stock_data(
                self.symbol, period, interval
            )
            
            self.data = self.data_manager.calculate_technical_indicators(self.data)
            
            self._prepare_environment()
            
        except Exception as e:
            self.logger.error(f"Error cargando datos: {e}")
            raise
    
    def _update_predictor_cache(self):
        """
        Actualiza cache de predictores para optimizar performance
        """
        try:
            # Verificar si necesita actualización
            if self.current_step - self.cache_step_last_update < self.cache_interval:
                return
            
            # Obtener datos hasta el step actual
            current_data = self.data.iloc[:self.current_step + 1].copy()
            
            # Predicción de régimen de mercado
            regime, regime_confidence = self.regime_predictor.predict_regime(current_data)
            
            # Análisis de sentimiento
            sentiment_data = self.sentiment_analyzer.get_market_sentiment(self.symbol)
            
            # Guardar en cache
            self.predictor_cache = {
                'regime': regime,
                'regime_confidence': regime_confidence,
                'sentiment_score': sentiment_data.get('sentiment_score', 0.5),
                'sentiment_trend': sentiment_data.get('sentiment_trend', 'neutral'),
                'sentiment_confidence': sentiment_data.get('confidence', 0.5),
                'news_count': sentiment_data.get('news_count', 0)
            }
            
            self.cache_step_last_update = self.current_step
            
        except Exception as e:
            self.logger.debug(f"Error cache predictores: {e}")
            # Valores por defecto
            self.predictor_cache = {
                'regime': 1, 'regime_confidence': 0.5,
                'sentiment_score': 0.5, 'sentiment_trend': 'neutral',
                'sentiment_confidence': 0.5, 'news_count': 0
            }
    
    def _get_observation(self) -> np.ndarray:
        """
        Obtiene observación actual del entorno (estado)
        """
        if self.current_step >= len(self.data) - 1:
            return np.zeros(self.system_config.state_size)
        
        try:
            # Actualizar predictores si es necesario
            self._update_predictor_cache()
            
            current_price = float(self.data.iloc[self.current_step]['Close'])
            
            # === CARACTERÍSTICAS TÉCNICAS BÁSICAS ===
            
            # Returns de diferentes períodos
            price_returns = []
            for period in [1, 5, 10]:
                if self.current_step >= period:
                    past_price = float(self.data.iloc[self.current_step - period]['Close'])
                    ret = (current_price - past_price) / past_price
                    price_returns.append(ret)
                else:
                    price_returns.append(0.0)
            
            # Indicadores técnicos normalizados
            rsi = float(self.data.iloc[self.current_step].get('RSI', 50)) / 100.0
            macd = float(self.data.iloc[self.current_step].get('MACD', 0))
            macd_normalized = np.tanh(macd / current_price) if current_price != 0 else 0
            bb_position = float(self.data.iloc[self.current_step].get('BB_position', 0.5))
            sma_ratio = current_price / float(self.data.iloc[self.current_step].get('SMA_20', current_price)) - 1.0
            
            # Estado del portfolio
            position_value = self.shares_held * current_price
            position_ratio = position_value / self.net_worth if self.net_worth > 0 else 0.0
            cash_ratio = self.balance / self.net_worth if self.net_worth > 0 else 1.0
            
            # Métricas de performance
            total_return = (self.net_worth - self.initial_balance) / self.initial_balance
            drawdown = (self.max_net_worth - self.net_worth) / self.max_net_worth if self.max_net_worth > 0 else 0.0
            
            # Volatilidad reciente
            recent_prices = self.data.iloc[max(0, self.current_step-20):self.current_step+1]['Close']
            volatility = float(recent_prices.std() / recent_prices.mean()) if len(recent_prices) > 1 and recent_prices.mean() != 0 else 0.0
            
            # Factor temporal (hora del día para intradía)
            time_factor = (self.current_step % 78) / 78.0  # Asumiendo datos de 5min
            
            # === CARACTERÍSTICAS DE PREDICTORES ===
            
            # Market Regime (one-hot encoding)
            regime = self.predictor_cache.get('regime', 1)
            regime_bullish = 1.0 if regime == 2 else 0.0
            regime_bearish = 1.0 if regime == 0 else 0.0
            regime_confidence = self.predictor_cache.get('regime_confidence', 0.5)
            
            # Sentiment Analysis
            sentiment_score = self.predictor_cache.get('sentiment_score', 0.5)
            news_impact = min(1.0, self.predictor_cache.get('news_count', 0) / 10.0)
            
            # === COMBINAR TODAS LAS CARACTERÍSTICAS ===
            
            observation = np.array([
                # Características técnicas (15)
                price_returns[0], price_returns[1], price_returns[2],  # 3
                rsi, macd_normalized, bb_position, sma_ratio,         # 4
                position_ratio, cash_ratio, total_return, drawdown,   # 4
                volatility, time_factor,                              # 2
                np.clip(total_return * 10, -1, 1),                    # 1 - scaled return
                np.clip(position_ratio * 2, 0, 1),                    # 1 - scaled position
                
                # Características de predictores (5)
                regime_bullish, regime_bearish, regime_confidence,    # 3
                sentiment_score, news_impact                          # 2
            ], dtype=np.float32)
            
            # Limpiar NaN/Inf
            observation = np.nan_to_num(observation, nan=0.0, posinf=1.0, neginf=-1.0)
            
            return observation
            
        except Exception as e:
            self.logger.error(f"Error obteniendo obs: {e}")
            return np.zeros(self.system_config.state_size, dtype=np.float32)
    
    def _calculate_reward(self, action: int, previous_net_worth: float) -> float:
        """
        Calcula recompensa basada en acción y cambio en net worth
        """
        try:
            # Cambio en net worth (recompensa base)
            net_worth_change = self.net_worth - previous_net_worth
            base_reward = net_worth_change / self.initial_balance * 10.0
            
            total_reward = base_reward
            
            # === BONIFICACIONES POR PREDICTORES ===
            
            regime = self.predictor_cache.get('regime', 1)
            regime_confidence = self.predictor_cache.get('regime_confidence', 0.5)
            sentiment_score = self.predictor_cache.get('sentiment_score', 0.5)
            
            # Bonificación por trading en dirección del régimen
            if action == 1:  # Buy
                if regime == 2:  # Régimen alcista
                    total_reward += self.config.regime_bonus * regime_confidence
                if sentiment_score > 0.6:  # Sentimiento positivo
                    total_reward += self.config.sentiment_bonus
                    
            elif action == 2:  # Sell
                if regime == 0:  # Régimen bajista
                    total_reward += self.config.regime_bonus * regime_confidence
                if sentiment_score < 0.4:  # Sentimiento negativo
                    total_reward += self.config.sentiment_bonus
            
            # === BONIFICACIONES POR PERFORMANCE ===
            
            total_return = (self.net_worth - self.initial_balance) / self.initial_balance
            
            # Bonificación por alcanzar target range (0.5-2%)
            if self.config.profit_target_min <= total_return <= self.config.profit_target_max:
                total_reward += self.config.profit_bonus
            elif total_return > self.config.profit_target_max:
                total_reward += self.config.profit_bonus * 0.4  # Bonificación menor por exceso
            
            # === PENALIZACIONES ===
            
            # Penalización por drawdown excesivo
            drawdown = (self.max_net_worth - self.net_worth) / self.max_net_worth if self.max_net_worth > 0 else 0.0
            if drawdown > self.config.max_drawdown:
                total_reward -= self.config.drawdown_penalty * drawdown
            
            # Penalización por overtrading
            trades_ratio = len(self.trades) / max(1, self.current_step - 50)
            if trades_ratio > self.config.overtrading_threshold:
                total_reward -= self.config.overtrading_penalty
            
            # Penalización por costos de transacción
            if action != 0:  # Buy o Sell
                total_reward -= self.config.transaction_penalty
            
            return float(total_reward)
            
        except Exception as e:
            self.logger.error(f"Error calculando reward: {e}")
            return 0.0
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        """
        Ejecuta una acción en el entorno
        
        Args:
            action: 0=Hold, 1=Buy, 2=Sell
            
        Returns:
            Tuple[observation, reward, done]
        """
        if self.current_step >= self.max_steps - 1:
            return self._get_observation(), 0.0, True
        
        try:
            previous_net_worth = self.net_worth
            current_price = float(self.data.iloc[self.current_step]['Close'])
            
            # Ejecutar acción
            if action == 1:  # Buy
                self._execute_buy(current_price)
            elif action == 2:  # Sell
                self._execute_sell(current_price)
            # action == 0 (Hold) no requiere ejecución
            
            # Actualizar net worth
            self.net_worth = self.balance + self.shares_held * current_price
            
            # Actualizar máximo net worth
            if self.net_worth > self.max_net_worth:
                self.max_net_worth = self.net_worth
            
            # Calcular recompensa
            reward = self._calculate_reward(action, previous_net_worth)
            
            # Guardar historial
            self.action_history.append(action)
            self.portfolio_history.append({
                'step': self.current_step,
                'price': current_price,
                'balance': self.balance,
                'shares': self.shares_held,
                'net_worth': self.net_worth,
                'action': action,
                'reward': reward
            })
            
            # Avanzar step
            self.current_step += 1
            
            # Verificar si terminó
            done = (self.current_step >= self.max_steps - 1 or 
                   self.net_worth <= self.initial_balance * 0.5)  # Stop loss 50%
            
            # Obtener nueva observación
            observation = self._get_observation()
            
            return observation, reward, done
            
        except Exception as e:
            self.logger.error(f"Error en step: {e}")
            return self._get_observation(), 0.0, True
    
    def _execute_buy(self, current_price: float):
        """
        Ejecuta orden de compra
        """
        try:
            # Verificar si hay suficiente balance
            min_cost = self.config.min_shares * current_price * (1 + self.config.transaction_cost)
            
            if self.balance < min_cost:
                return  # No hay suficiente dinero
            
            # Calcular máximo de shares que se pueden comprar
            max_affordable = int(self.balance * self.config.max_position_size / 
                               (current_price * (1 + self.config.transaction_cost)))
            
            # Comprar en lotes mínimos
            shares_to_buy = min(max_affordable, self.config.min_shares)
            
            if shares_to_buy > 0:
                total_cost = shares_to_buy * current_price * (1 + self.config.transaction_cost)
                
                if total_cost <= self.balance:
                    self.balance -= total_cost
                    self.shares_held += shares_to_buy
                    
                    # Registrar trade
                    trade = {
                        'step': self.current_step,
                        'type': 'BUY',
                        'price': current_price,
                        'shares': shares_to_buy,
                        'cost': total_cost,
                        'balance_after': self.balance,
                        'timestamp': datetime.now()
                    }
                    
                    self.trades.append(trade)
                    
        except Exception as e:
            self.logger.error(f"Error ejecutando compra: {e}")
    
    def _execute_sell(self, current_price: float):
        """
        Ejecuta orden de venta
        """
        try:
            if self.shares_held <= 0:
                return  # No hay shares para vender
            
            # Vender todas las shares
            revenue = self.shares_held * current_price * (1 - self.config.transaction_cost)
            
            # Registrar trade
            trade = {
                'step': self.current_step,
                'type': 'SELL',
                'price': current_price,
                'shares': self.shares_held,
                'revenue': revenue,
                'balance_before': self.balance,
                'timestamp': datetime.now()
            }
            
            self.balance += revenue
            self.shares_held = 0
            
            self.trades.append(trade)
            
        except Exception as e:
            self.logger.error(f"Error ejecutando venta: {e}")
    
    def reset(self) -> np.ndarray:
        """
        Reinicia el entorno para un nuevo episodio
        """
        try:
            # Reiniciar estado del portfolio
            self.balance = self.initial_balance
            self.shares_held = 0
            self.net_worth = self.initial_balance
            self.max_net_worth = self.initial_balance
            
            # Reiniciar step (con pequeña variación para evitar overfitting)
            base_start = max(50, len(self.data) // 10)
            variation = np.random.randint(-10, 11) if len(self.data) > base_start + 20 else 0
            self.current_step = max(50, base_start + variation)
            
            # Limpiar historial
            self.trades = []
            self.portfolio_history = []
            self.action_history = []
            
            # Limpiar cache
            self.predictor_cache = {}
            self.cache_step_last_update = -1
            
            return self._get_observation()
            
        except Exception as e:
            self.logger.error(f"Error reseteando env: {e}")
            return np.zeros(self.system_config.state_size, dtype=np.float32)
    
    def get_performance_metrics(self) -> Dict:
        """
        Calcula métricas de performance del episodio
        """
        try:
            if not self.portfolio_history:
                return {}
            
            # Extraer valores del portfolio
            portfolio_values = np.array([entry['net_worth'] for entry in self.portfolio_history])
            
            # Calcular métricas usando utils
            metrics = PerformanceMetrics.generate_performance_report(portfolio_values)
            
            # Métricas específicas del entorno
            metrics.update({
                'symbol': self.symbol,
                'total_trades': len(self.trades),
                'final_balance': self.balance,
                'final_shares': self.shares_held,
                'final_net_worth': self.net_worth,
                'max_drawdown_amount': self.max_net_worth - min(portfolio_values) if portfolio_values.size > 0 else 0,
                'trading_days': len(self.portfolio_history),
                'avg_trade_size': np.mean([abs(t['shares']) for t in self.trades]) if self.trades else 0
            })
            
            # Métricas de predictores
            if self.predictor_cache:
                metrics['final_regime'] = ['Bajista', 'Neutro', 'Alcista'][self.predictor_cache.get('regime', 1)]
                metrics['final_sentiment'] = self.predictor_cache.get('sentiment_trend', 'neutral')
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error calculando métricas: {e}")
            return {'error': str(e)}
    
    def get_trade_analysis(self) -> Dict:
        """
        Análisis detallado de trades
        """
        if not self.trades:
            return {'message': 'No trades ejecutados'}
        
        try:
            buys = [t for t in self.trades if t['type'] == 'BUY']
            sells = [t for t in self.trades if t['type'] == 'SELL']
            
            analysis = {
                'total_trades': len(self.trades),
                'buy_trades': len(buys),
                'sell_trades': len(sells),
                'first_trade': self.trades[0]['timestamp'].isoformat() if self.trades else None,
                'last_trade': self.trades[-1]['timestamp'].isoformat() if self.trades else None
            }
            
            if buys:
                analysis['avg_buy_price'] = np.mean([t['price'] for t in buys])
                analysis['total_invested'] = sum([t['cost'] for t in buys])
            
            if sells:
                analysis['avg_sell_price'] = np.mean([t['price'] for t in sells])
                analysis['total_revenue'] = sum([t['revenue'] for t in sells])
            
            # Calcular P&L por pares de trades
            if buys and sells:
                analysis['realized_pnl'] = analysis.get('total_revenue', 0) - analysis.get('total_invested', 0)
                if analysis.get('total_invested', 0) > 0:
                    analysis['realized_return_pct'] = (analysis['realized_pnl'] / analysis['total_invested']) * 100
            
            return analysis
            
        except Exception as e:
            self.logger.error(f"Error en análisis de trades: {e}")
            return {'error': str(e)}
    
    def render(self, save_path: str = None):
        """
        Visualiza el performance del trading
        """
        try:
            import matplotlib.pyplot as plt
            
            if not self.portfolio_history:
                self.logger.warning("No hay datos para visualizar")
                return
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle(f'Trading Performance - {self.symbol}', fontsize=16)
            
            # Datos para plotting
            steps = [entry['step'] for entry in self.portfolio_history]
            prices = [entry['price'] for entry in self.portfolio_history]
            net_worths = [entry['net_worth'] for entry in self.portfolio_history]
            actions = [entry['action'] for entry in self.portfolio_history]
            
            # 1. Precio y acciones
            ax1 = axes[0, 0]
            ax1.plot(steps, prices, label='Precio', color='blue', alpha=0.7)
            
            # Marcar trades
            buys = [(step, price) for step, price, action in zip(steps, prices, actions) if action == 1]
            sells = [(step, price) for step, price, action in zip(steps, prices, actions) if action == 2]
            
            if buys:
                buy_steps, buy_prices = zip(*buys)
                ax1.scatter(buy_steps, buy_prices, color='green', marker='^', s=100, label='Buy', zorder=5)
            
            if sells:
                sell_steps, sell_prices = zip(*sells)
                ax1.scatter(sell_steps, sell_prices, color='red', marker='v', s=100, label='Sell', zorder=5)
            
            ax1.set_title('Precio y Decisiones de Trading')
            ax1.set_xlabel('Step')
            ax1.set_ylabel('Precio')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 2. Portfolio value
            ax2 = axes[0, 1]
            ax2.plot(steps, net_worths, label='Net Worth', color='purple')
            ax2.axhline(y=self.initial_balance, color='gray', linestyle='--', label='Capital Inicial')
            ax2.set_title('Evolución del Portfolio')
            ax2.set_xlabel('Step')
            ax2.set_ylabel('Valor ($)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 3. Distribución de acciones
            ax3 = axes[1, 0]
            action_counts = [actions.count(i) for i in range(3)]
            action_labels = ['Hold', 'Buy', 'Sell']
            bars = ax3.bar(action_labels, action_counts, color=['gray', 'green', 'red'])
            ax3.set_title('Distribución de Acciones')
            ax3.set_ylabel('Frecuencia')
            
            # Agregar valores en las barras
            for bar, count in zip(bars, action_counts):
                if count > 0:
                    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                            str(count), ha='center', va='bottom')
            
            # 4. Returns acumulativos
            ax4 = axes[1, 1]
            returns = [(nw - self.initial_balance) / self.initial_balance * 100 for nw in net_worths]
            ax4.plot(steps, returns, label='Returns (%)', color='orange')
            ax4.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
            ax4.set_title('Returns Acumulativos')
            ax4.set_xlabel('Step')
            ax4.set_ylabel('Return (%)')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                self.logger.info(f"Gráfico guardado: {save_path}")
            
            plt.show()
            
        except Exception as e:
            self.logger.error(f"Error renderizando: {e}")

class MultiAssetTradingEnvironment:
    """
    Entorno para trading de múltiples activos simultáneamente
    """
    
    def __init__(self, symbols: List[str], config: TradingConfig = None):
        self.symbols = symbols
        self.config = config or TradingConfig()
        self.logger = system_logger
        
        # Crear entornos individuales
        self.environments = {}
        self.multi_data_manager = MultiSymbolDataManager()
        
        # Estado agregado
        self.total_balance = self.config.initial_balance
        self.asset_allocations = {symbol: 0.0 for symbol in symbols}
        
        self.logger.info(f"Multi-env creado: {len(symbols)} símbolos")
    
    def add_symbol(self, symbol: str, data: pd.DataFrame = None):
        """Agrega un nuevo símbolo al entorno"""
        try:
            env = TradingEnvironment(symbol, data, self.config)
            self.environments[symbol] = env
            self.asset_allocations[symbol] = 0.0
            
            self.logger.debug(f"Símbolo agregado: {symbol}")
            
        except Exception as e:
            self.logger.error(f"Error agregando {symbol}: {e}")
    
    def get_market_overview(self) -> Dict:
        """Obtiene resumen del mercado multi-asset"""
        try:
            overview = {
                'total_symbols': len(self.environments),
                'total_balance': self.total_balance,
                'asset_allocations': self.asset_allocations,
                'individual_performances': {}
            }
            
            total_net_worth = 0
            
            for symbol, env in self.environments.items():
                metrics = env.get_performance_metrics()
                overview['individual_performances'][symbol] = metrics
                total_net_worth += metrics.get('final_net_worth', env.initial_balance)
            
            overview['total_net_worth'] = total_net_worth
            overview['total_return'] = (total_net_worth - (len(self.environments) * self.config.initial_balance)) / (len(self.environments) * self.config.initial_balance) * 100
            
            return overview
            
        except Exception as e:
            self.logger.error(f"Error en overview: {e}")
            return {'error': str(e)}

if __name__ == "__main__":
    # Testing del módulo
    print("Testing TradingEnvironment Module")
    
    try:
        from data_manager import DataManager
        
        # Crear entorno de prueba
        dm = DataManager()
        data = dm.download_stock_data("AAPL", "30d", "1h")
        
        env = TradingEnvironment("AAPL", data)
        
        # Test reset
        obs = env.reset()
        print(f"Reset: obs shape {obs.shape}")
        
        # Test steps
        for i in range(10):
            action = np.random.randint(0, 3)
            obs, reward, done = env.step(action)
            
            if done:
                break
        
        print(f"Steps ejecutados: {i+1}")
        
        # Test métricas
        metrics = env.get_performance_metrics()
        print(f"Return: {metrics.get('total_return', 0):.2%}")
        
        # Test análisis de trades
        trade_analysis = env.get_trade_analysis()
        print(f"Trades: {trade_analysis.get('total_trades', 0)}")
        
    except Exception as e:
        print(f"Error en testing: {e}")
    
    print("TradingEnvironment module funcionando")
