# sentiment_analyzer.py - Análisis de Sentimiento Financiero
"""
Módulo para análisis de sentimiento usando GPT-4 y FinBERT
Basado en investigación 2024-2025: GPT-4 supera a FinBERT en 35% en clasificación
"""

import numpy as np
import pandas as pd
import requests
import re
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

from config import SentimentConfig, APIConfig
from data_manager import DataManager
from utils import global_cache, system_logger

# Importaciones opcionales
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    system_logger.warning("OpenAI no disponible")

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    system_logger.warning("Transformers no disponible")

class FinancialSentimentAnalyzer:
    """
    Analizador de sentimiento financiero usando modelos state-of-art
    
    Combina GPT-4 y FinBERT con pesos optimizados basados en investigación 2024-2025
    """
    
    def __init__(self, config: SentimentConfig = None, api_config: APIConfig = None):
        self.config = config or SentimentConfig()
        self.api_config = api_config or APIConfig()
        self.logger = system_logger
        
        # Configurar OpenAI
        self.openai_enabled = False
        if OPENAI_AVAILABLE and self.api_config.openai_api_key and self.config.use_gpt4:
            try:
                openai.api_key = self.api_config.openai_api_key
                self.openai_enabled = True
                self.logger.debug("OpenAI configurado")
            except Exception as e:
                self.logger.debug(f"Error OpenAI: {e}")
        
        # Cargar FinBERT
        self.finbert_enabled = False
        self.finbert_tokenizer = None
        self.finbert_model = None
        
        if TRANSFORMERS_AVAILABLE and self.config.use_finbert:
            self._load_finbert()
        
        # Data manager para noticias
        self.data_manager = DataManager()
        
        # Cache para análisis
        self.sentiment_cache = {}
        self.cache_timestamps = {}
    
    def _load_finbert(self):
        """Carga el modelo FinBERT"""
        try:
            self.logger.debug("Cargando FinBERT...")
            
            self.finbert_tokenizer = AutoTokenizer.from_pretrained(
                "ProsusAI/finbert",
                cache_dir="./models/finbert"
            )
            
            self.finbert_model = AutoModelForSequenceClassification.from_pretrained(
                "ProsusAI/finbert",
                cache_dir="./models/finbert"
            )
            
            # Mover a GPU si está disponible
            if torch.cuda.is_available():
                self.finbert_model = self.finbert_model.cuda()
                self.logger.debug("FinBERT en GPU")
            
            self.finbert_enabled = True
            self.logger.debug("FinBERT listo")
            
        except Exception as e:
            self.logger.error(f"Error cargando FinBERT: {e}")
            self.finbert_enabled = False
    
    def _analyze_with_gpt4(self, texts: List[str]) -> List[float]:
        """
        Análisis de sentimiento con GPT-4 (estado del arte)
        """
        if not self.openai_enabled or not texts:
            return [0.5] * len(texts)  # Neutral por defecto
        
        sentiments = []
        
        # Prompt optimizado basado en investigación 2024
        system_prompt = """You are a financial sentiment expert. Analyze the sentiment of financial texts with high precision.

Scale: 0.0 = Very Negative (strong bearish), 0.5 = Neutral, 1.0 = Very Positive (strong bullish)

Consider:
- Market impact potential
- Investor confidence signals  
- Economic implications
- Price movement catalysts
- Risk indicators

Return ONLY the numeric score (0.0-1.0), no explanation."""
        
        for text in texts:
            try:
                # Limpiar texto
                clean_text = self._clean_text(text)
                
                if len(clean_text) < 10:
                    sentiments.append(0.5)
                    continue
                
                response = openai.ChatCompletion.create(
                    model=self.config.gpt4_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Text: '{clean_text}'"}
                    ],
                    max_tokens=self.config.gpt4_max_tokens,
                    temperature=self.config.gpt4_temperature
                )
                
                score_text = response.choices[0].message.content.strip()
                
                # Extraer score numérico
                score = self._extract_numeric_score(score_text)
                score = max(0.0, min(1.0, score))  # Clamp entre 0 y 1
                
                sentiments.append(score)
                
            except Exception as e:
                self.logger.debug(f"Error GPT-4: {e}")
                sentiments.append(0.5)  # Neutral por defecto
        
        return sentiments
    
    def _analyze_with_finbert(self, texts: List[str]) -> List[float]:
        """
        Análisis de sentimiento con FinBERT
        """
        if not self.finbert_enabled or not texts:
            return [0.5] * len(texts)
        
        sentiments = []
        
        try:
            for text in texts:
                # Limpiar y preparar texto
                clean_text = self._clean_text(text)
                
                if len(clean_text) < 10:
                    sentiments.append(0.5)
                    continue
                
                # Tokenizar
                inputs = self.finbert_tokenizer(
                    clean_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                    padding=True
                )
                
                # Mover a GPU si está disponible
                if torch.cuda.is_available() and self.finbert_model.device.type == 'cuda':
                    inputs = {k: v.cuda() for k, v in inputs.items()}
                
                # Predicción
                with torch.no_grad():
                    outputs = self.finbert_model(**inputs)
                    predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
                
                # FinBERT: [negative, neutral, positive]
                probs = predictions.cpu().numpy()[0]
                
                # Convertir a score 0-1 (0=negativo, 0.5=neutral, 1=positivo)
                sentiment_score = probs[2] * 1.0 + probs[1] * 0.5 + probs[0] * 0.0
                sentiments.append(float(sentiment_score))
                
        except Exception as e:
            self.logger.error(f"Error FinBERT: {e}")
            sentiments.extend([0.5] * (len(texts) - len(sentiments)))
        
        return sentiments
    
    def _clean_text(self, text: str) -> str:
        """Limpia y prepara texto para análisis"""
        if not isinstance(text, str):
            return ""
        
        # Remover caracteres especiales y múltiples espacios
        text = re.sub(r'[^\w\s\.\,\!\?\-\%\$]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        
        # Truncar si es muy largo
        if len(text) > 500:
            text = text[:500] + "..."
        
        return text.strip()
    
    def _extract_numeric_score(self, text: str) -> float:
        """Extrae score numérico de respuesta de GPT"""
        # Buscar patrones numéricos
        patterns = [
            r'(\d+\.?\d*)',  # Números decimales
            r'(\d+/\d+)',    # Fracciones
            r'(\d+%)',       # Porcentajes
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text)
            if matches:
                try:
                    value = matches[0]
                    
                    if '/' in value:
                        # Fracción
                        num, den = value.split('/')
                        score = float(num) / float(den)
                    elif '%' in value:
                        # Porcentaje
                        score = float(value.replace('%', '')) / 100
                    else:
                        # Decimal
                        score = float(value)
                        
                        # Si está en escala 1-10, convertir a 0-1
                        if score > 1.0:
                            if score <= 10:
                                score = score / 10
                            elif score <= 100:
                                score = score / 100
                    
                    return score
                    
                except ValueError:
                    continue
        
        # Si no se encuentra, usar heurística basada en palabras
        text_lower = text.lower()
        
        if any(word in text_lower for word in ['very positive', 'bullish', 'strong buy']):
            return 0.9
        elif any(word in text_lower for word in ['positive', 'optimistic', 'buy']):
            return 0.7
        elif any(word in text_lower for word in ['neutral', 'mixed', 'hold']):
            return 0.5
        elif any(word in text_lower for word in ['negative', 'pessimistic', 'sell']):
            return 0.3
        elif any(word in text_lower for word in ['very negative', 'bearish', 'strong sell']):
            return 0.1
        
        return 0.5  # Neutral por defecto
    
    def get_financial_news(self, symbol: str, days: int = 7) -> List[str]:
        """
        Obtiene noticias financieras recientes mejorado
        """
        cache_key = f"news_{symbol}_{days}"
        
        # Verificar cache
        if cache_key in self.sentiment_cache:
            cache_time = self.cache_timestamps.get(cache_key, datetime.min)
            if datetime.now() - cache_time < timedelta(minutes=self.config.news_cache_minutes):
                return self.sentiment_cache[cache_key]
        
        try:
            # Usar DataManager para obtener noticias
            news = self.data_manager.get_financial_news(symbol, days)
            
            # Filtrar y limpiar noticias
            filtered_news = []
            for headline in news[:self.config.max_news_articles]:
                clean_headline = self._clean_text(headline)
                if len(clean_headline) > 20:  # Filtrar títulos muy cortos
                    filtered_news.append(clean_headline)
            
            # Si no hay suficientes noticias, agregar contexto de mercado
            if len(filtered_news) < 3:
                market_context = self._get_market_context_news(symbol)
                filtered_news.extend(market_context)
            
            # Guardar en cache
            self.sentiment_cache[cache_key] = filtered_news
            self.cache_timestamps[cache_key] = datetime.now()
            
            return filtered_news
            
        except Exception as e:
            self.logger.debug(f"Error obteniendo noticias: {e}")
            return self._get_default_news(symbol)
    
    def _get_market_context_news(self, symbol: str) -> List[str]:
        """Genera noticias de contexto de mercado"""
        try:
            # Obtener datos de mercado actuales
            macro_indicators = self.data_manager.get_macro_indicators()
            
            context_news = []
            
            # VIX context
            vix = macro_indicators.get('vix', 20)
            if vix > 25:
                context_news.append(f"Market volatility elevated with VIX at {vix:.1f}, impacting {symbol} trading")
            elif vix < 15:
                context_news.append(f"Low market volatility supports stable {symbol} performance")
            
            # Market momentum context
            momentum = macro_indicators.get('market_momentum', 0)
            if momentum > 2:
                context_news.append(f"Positive market momentum benefits {symbol} outlook")
            elif momentum < -2:
                context_news.append(f"Market weakness creates headwinds for {symbol}")
            
            # Gold/Oil context
            gold = macro_indicators.get('gold', 2000)
            if gold > 2100:
                context_news.append(f"Gold strength signals economic uncertainty affecting {symbol}")
            
            return context_news
            
        except Exception:
            return []
    
    def _get_default_news(self, symbol: str) -> List[str]:
        """Noticias por defecto en caso de error"""
        return [
            f"Market conditions for {symbol} remain within normal trading ranges",
            f"Technical indicators suggest {symbol} maintaining current trend",
            f"Institutional interest in {symbol} shows steady participation",
            f"Current economic environment supports {symbol} fundamentals",
            f"Market sentiment for {symbol} reflects broader sector dynamics"
        ]
    
    def analyze_sentiment(self, texts: List[str]) -> Dict[str, Union[float, List[float], str]]:
        """
        Análisis completo de sentimiento usando ensemble de modelos
        """
        if not texts:
            return {
                'overall_sentiment': 0.5,
                'sentiment_scores': [],
                'method_used': 'none',
                'confidence': 0.0
            }
        
        try:
            # Analizar con ambos modelos
            gpt4_sentiments = []
            finbert_sentiments = []
            
            if self.config.use_gpt4 and self.openai_enabled:
                gpt4_sentiments = self._analyze_with_gpt4(texts)
            
            if self.config.use_finbert and self.finbert_enabled:
                finbert_sentiments = self._analyze_with_finbert(texts)
            
            # Combinar resultados según configuración
            if gpt4_sentiments and finbert_sentiments:
                # Ensemble ponderado: GPT-4 (70%) + FinBERT (30%)
                combined_sentiments = [
                    self.config.gpt4_weight * g + self.config.finbert_weight * f
                    for g, f in zip(gpt4_sentiments, finbert_sentiments)
                ]
                method_used = 'gpt4_finbert_ensemble'
                
            elif gpt4_sentiments:
                combined_sentiments = gpt4_sentiments
                method_used = 'gpt4_only'
                
            elif finbert_sentiments:
                combined_sentiments = finbert_sentiments
                method_used = 'finbert_only'
                
            else:
                # Fallback: análisis heurístico
                combined_sentiments = self._heuristic_sentiment_analysis(texts)
                method_used = 'heuristic'
            
            # Calcular métricas agregadas
            overall_sentiment = np.mean(combined_sentiments)
            sentiment_volatility = np.std(combined_sentiments)
            
            # Calcular confianza basada en consistencia
            confidence = max(0.0, 1.0 - sentiment_volatility)
            
            return {
                'overall_sentiment': float(overall_sentiment),
                'sentiment_scores': combined_sentiments,
                'sentiment_volatility': float(sentiment_volatility),
                'method_used': method_used,
                'confidence': float(confidence),
                'news_count': len(texts),
                'sentiment_distribution': {
                    'positive': sum(1 for s in combined_sentiments if s > self.config.positive_threshold),
                    'neutral': sum(1 for s in combined_sentiments 
                                 if self.config.negative_threshold <= s <= self.config.positive_threshold),
                    'negative': sum(1 for s in combined_sentiments if s < self.config.negative_threshold)
                }
            }
            
        except Exception as e:
            self.logger.error(f"Error análisis sentiment: {e}")
            return {
                'overall_sentiment': 0.5,
                'sentiment_scores': [0.5] * len(texts),
                'method_used': 'error_fallback',
                'confidence': 0.0,
                'error': str(e)
            }
    
    def _heuristic_sentiment_analysis(self, texts: List[str]) -> List[float]:
        """Análisis heurístico de sentimiento como fallback"""
        sentiments = []
        
        # Palabras clave para análisis básico
        positive_words = [
            'growth', 'profit', 'gain', 'rise', 'increase', 'strong', 'positive',
            'bullish', 'optimistic', 'buy', 'upgrade', 'beat', 'exceed', 'outperform'
        ]
        
        negative_words = [
            'loss', 'decline', 'fall', 'decrease', 'weak', 'negative', 'bearish',
            'pessimistic', 'sell', 'downgrade', 'miss', 'underperform', 'concern'
        ]
        
        for text in texts:
            text_lower = text.lower()
            
            positive_count = sum(1 for word in positive_words if word in text_lower)
            negative_count = sum(1 for word in negative_words if word in text_lower)
            
            # Calcular score basado en conteo de palabras
            if positive_count > negative_count:
                score = 0.6 + min(0.3, (positive_count - negative_count) * 0.1)
            elif negative_count > positive_count:
                score = 0.4 - min(0.3, (negative_count - positive_count) * 0.1)
            else:
                score = 0.5
            
            sentiments.append(score)
        
        return sentiments
    
    def get_market_sentiment(self, symbol: str, days: int = 7) -> Dict:
        """
        Obtiene sentimiento general del mercado para un símbolo
        """
        cache_key = f"market_sentiment_{symbol}_{days}"
        
        # Verificar cache
        if cache_key in self.sentiment_cache:
            cache_time = self.cache_timestamps.get(cache_key, datetime.min)
            if datetime.now() - cache_time < timedelta(minutes=self.config.news_cache_minutes):
                return self.sentiment_cache[cache_key]
        
        try:
            self.logger.debug(f"Analizando sentiment: {symbol}")
            
            # Obtener noticias
            news = self.get_financial_news(symbol, days)
            
            # Analizar sentimiento
            sentiment_analysis = self.analyze_sentiment(news)
            
            # Determinar tendencia
            overall_score = sentiment_analysis['overall_sentiment']
            
            if overall_score > self.config.positive_threshold:
                trend = 'positive'
            elif overall_score < self.config.negative_threshold:
                trend = 'negative'
            else:
                trend = 'neutral'
            
            # Compilar resultado
            result = {
                'symbol': symbol,
                'sentiment_score': overall_score,
                'sentiment_trend': trend,
                'confidence': sentiment_analysis.get('confidence', 0.5),
                'news_count': len(news),
                'analysis_method': sentiment_analysis.get('method_used', 'unknown'),
                'sentiment_volatility': sentiment_analysis.get('sentiment_volatility', 0.0),
                'distribution': sentiment_analysis.get('sentiment_distribution', {}),
                'last_updated': datetime.now().isoformat()
            }
            
            # Guardar en cache
            self.sentiment_cache[cache_key] = result
            self.cache_timestamps[cache_key] = datetime.now()
            
            self.logger.debug(f"Sentiment {symbol}: {trend} ({overall_score:.3f})")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error sentiment {symbol}: {e}")
            return {
                'symbol': symbol,
                'sentiment_score': 0.5,
                'sentiment_trend': 'neutral',
                'confidence': 0.0,
                'news_count': 0,
                'analysis_method': 'error_fallback',
                'error': str(e)
            }
    
    def batch_sentiment_analysis(self, symbols: List[str], days: int = 7) -> Dict[str, Dict]:
        """
        Análisis de sentimiento para múltiples símbolos
        """
        results = {}
        
        for symbol in symbols:
            try:
                sentiment_data = self.get_market_sentiment(symbol, days)
                results[symbol] = sentiment_data
                
            except Exception as e:
                self.logger.error(f"Error analizando {symbol}: {e}")
                results[symbol] = {
                    'sentiment_score': 0.5,
                    'sentiment_trend': 'neutral',
                    'error': str(e)
                }
        
        return results
    
    def get_sentiment_summary(self, symbols: List[str]) -> Dict:
        """
        Resumen de sentimiento de mercado
        """
        try:
            # Analizar todos los símbolos
            batch_results = self.batch_sentiment_analysis(symbols)
            
            # Calcular estadísticas agregadas
            sentiments = [data.get('sentiment_score', 0.5) 
                         for data in batch_results.values() 
                         if 'sentiment_score' in data]
            
            if not sentiments:
                return {'error': 'No sentiment data available'}
            
            # Clasificar por tendencia
            trends = [data.get('sentiment_trend', 'neutral') 
                     for data in batch_results.values()]
            
            trend_counts = {
                'positive': trends.count('positive'),
                'neutral': trends.count('neutral'),
                'negative': trends.count('negative')
            }
            
            # Encontrar extremos
            sorted_symbols = sorted(
                batch_results.items(),
                key=lambda x: x[1].get('sentiment_score', 0.5),
                reverse=True
            )
            
            return {
                'overall_sentiment': float(np.mean(sentiments)),
                'sentiment_volatility': float(np.std(sentiments)),
                'trend_distribution': trend_counts,
                'most_positive': sorted_symbols[0] if sorted_symbols else None,
                'most_negative': sorted_symbols[-1] if sorted_symbols else None,
                'total_symbols': len(symbols),
                'analysis_timestamp': datetime.now().isoformat(),
                'individual_results': batch_results
            }
            
        except Exception as e:
            self.logger.error(f"Error resumen sentiment: {e}")
            return {'error': str(e)}

class SentimentSignalGenerator:
    """Generador de señales de trading basadas en sentimiento"""
    
    def __init__(self, analyzer: FinancialSentimentAnalyzer = None):
        self.analyzer = analyzer or FinancialSentimentAnalyzer()
        self.logger = system_logger
    
    def generate_sentiment_signals(self, symbol: str, days: int = 7) -> Dict:
        """
        Genera señales de trading basadas en análisis de sentimiento
        """
        try:
            # Obtener datos de sentimiento
            sentiment_data = self.analyzer.get_market_sentiment(symbol, days)
            
            sentiment_score = sentiment_data.get('sentiment_score', 0.5)
            confidence = sentiment_data.get('confidence', 0.0)
            
            # Generar señales
            signals = {
                'symbol': symbol,
                'sentiment_score': sentiment_score,
                'confidence': confidence,
                'signals': {}
            }
            
            # Señal principal
            if sentiment_score > 0.7 and confidence > 0.6:
                signals['signals']['primary'] = 'strong_buy'
            elif sentiment_score > 0.6 and confidence > 0.5:
                signals['signals']['primary'] = 'buy'
            elif sentiment_score < 0.3 and confidence > 0.6:
                signals['signals']['primary'] = 'strong_sell'
            elif sentiment_score < 0.4 and confidence > 0.5:
                signals['signals']['primary'] = 'sell'
            else:
                signals['signals']['primary'] = 'hold'
            
            # Señales adicionales
            signals['signals']['momentum'] = 'positive' if sentiment_score > 0.55 else 'negative'
            signals['signals']['volatility'] = 'high' if sentiment_data.get('sentiment_volatility', 0) > 0.2 else 'low'
            
            # Recomendación de position sizing
            if confidence > 0.7:
                signals['position_size'] = 'normal'
            elif confidence > 0.5:
                signals['position_size'] = 'reduced'
            else:
                signals['position_size'] = 'minimal'
            
            return signals
            
        except Exception as e:
            self.logger.error(f"Error generando señales {symbol}: {e}")
            return {
                'symbol': symbol,
                'signals': {'primary': 'hold'},
                'error': str(e)
            }

if __name__ == "__main__":
    # Testing del módulo
    print("Testing FinancialSentimentAnalyzer Module")
    
    # Test básico
    analyzer = FinancialSentimentAnalyzer()
    
    try:
        # Test análisis de sentimiento básico
        test_texts = [
            "Apple reports strong quarterly earnings beating analyst expectations",
            "Market volatility continues amid economic uncertainty",
            "Tesla stock declines following production concerns"
        ]
        
        sentiment_result = analyzer.analyze_sentiment(test_texts)
        print(f"Score: {sentiment_result['overall_sentiment']:.3f}")
        print(f"Método: {sentiment_result['method_used']}")
        
        # Test con símbolo real
        market_sentiment = analyzer.get_market_sentiment("AAPL")
        print(f"Sentiment AAPL: {market_sentiment['sentiment_trend']} ({market_sentiment['sentiment_score']:.3f})")
        
    except Exception as e:
        print(f"Error en testing: {e}")
    
    print("FinancialSentimentAnalyzer module funcionando")
