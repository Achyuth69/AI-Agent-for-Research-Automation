"""
Production-Ready Advanced AI Research Agent
Combines all advanced features in a stable, optimized implementation
"""

import re
import json
import asyncio
import aiohttp
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

try:
    import langdetect
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

@dataclass
class AgentConfig:
    max_results: int = 12
    chunk_size: int = 400
    top_passages: int = 5
    summary_sentences: int = 5
    timeout: int = 15
    embedding_model: str = "all-MiniLM-L6-v2"
    enable_clustering: bool = True
    enable_temporal_scoring: bool = True
    enable_caching: bool = True
    cache_duration_hours: int = 24
    min_credibility_score: float = 0.3

@dataclass
class Source:
    url: str
    title: str
    domain: str
    content: str
    credibility_score: float
    temporal_score: float
    language: str = "en"
    publication_date: Optional[datetime] = None

@dataclass
class ResearchResult:
    query: str
    refined_query: str
    summary: str
    confidence_score: float
    clustered_topics: List[Dict]
    sources: List[Source]
    temporal_insights: Dict
    total_sources_processed: int

class ProductionResearchAgent:
    def __init__(self, config: AgentConfig = None):
        self.config = config or AgentConfig()
        
        # Setup cache directory
        if self.config.enable_caching:
            self.cache_dir = Path("research_cache")
            self.cache_dir.mkdir(exist_ok=True)
        
        print("🚀 Initializing Production Research Agent...")
        
        # Load embedding model
        self.embedding_model = SentenceTransformer(self.config.embedding_model)
        
        # Load NLP model if available
        self.nlp = None
        if SPACY_AVAILABLE:
            try:
                self.nlp = spacy.load("en_core_web_sm")
                print("✅ spaCy NLP model loaded")
            except OSError:
                print("⚠️  spaCy model not found. Query expansion will be basic.")
        
        # Domain credibility mapping
        self.domain_credibility = {
            'wikipedia.org': 0.9, 'arxiv.org': 0.95, 'nature.com': 0.95,
            'science.org': 0.9, 'ieee.org': 0.9, 'acm.org': 0.9,
            'github.com': 0.8, 'stackoverflow.com': 0.8, 'medium.com': 0.6,
            'reddit.com': 0.4, 'quora.com': 0.5, 'blog': 0.5,
            'openai.com': 0.85, 'anthropic.com': 0.85, 'deepmind.com': 0.9,
            'mit.edu': 0.95, 'stanford.edu': 0.95, 'berkeley.edu': 0.95
        }
        
        print("✅ Production Research Agent ready!")
    
    def _get_cache_key(self, query: str) -> str:
        """Generate cache key for query."""
        return hashlib.md5(query.encode()).hexdigest()
    
    def _load_from_cache(self, query: str) -> Optional[ResearchResult]:
        """Load cached results if available and not expired."""
        if not self.config.enable_caching:
            return None
            
        cache_key = self._get_cache_key(query)
        cache_file = self.cache_dir / f"{cache_key}.json"
        
        if cache_file.exists():
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Check cache validity
                cache_time = datetime.fromisoformat(data['timestamp'])
                if datetime.now() - cache_time < timedelta(hours=self.config.cache_duration_hours):
                    print("📋 Loading from cache...")
                    # Convert back to dataclass
                    result_data = data['result']
                    result_data['sources'] = [Source(**s) for s in result_data['sources']]
                    return ResearchResult(**result_data)
            except Exception as e:
                print(f"⚠️  Cache load failed: {e}")
        
        return None
    
    def _save_to_cache(self, query: str, result: ResearchResult):
        """Save results to cache."""
        if not self.config.enable_caching:
            return
            
        cache_key = self._get_cache_key(query)
        cache_file = self.cache_dir / f"{cache_key}.json"
        
        try:
            cache_data = {
                'timestamp': datetime.now().isoformat(),
                'result': asdict(result)
            }
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache_data, f, indent=2, default=str)
            print("💾 Results cached for future use")
        except Exception as e:
            print(f"⚠️  Cache save failed: {e}")
    
    def expand_query(self, query: str) -> str:
        """Intelligently expand query using NLP or fallback to simple expansion."""
        if self.nlp:
            # Advanced NLP-based expansion
            doc = self.nlp(query)
            entities = [ent.text for ent in doc.ents]
            key_terms = [token.lemma_ for token in doc 
                        if token.pos_ in ['NOUN', 'ADJ'] and not token.is_stop]
            
            # Add related terms
            expanded_terms = set(key_terms[:3])  # Limit to avoid over-expansion
        else:
            # Simple keyword-based expansion
            expanded_terms = set()
        
        # Enhanced synonym mapping
        synonym_map = {
            'AI': ['artificial intelligence', 'machine learning', 'deep learning', 'neural networks'],
            'research': ['study', 'investigation', 'analysis', 'findings'],
            'agent': ['system', 'bot', 'assistant', 'autonomous system'],
            'automation': ['automated', 'automatic', 'autonomous'],
            'latest': ['recent', 'new', 'current', '2024', '2025'],
            'multimodal': ['multi-modal', 'vision-language', 'cross-modal'],
            'breakthrough': ['advancement', 'innovation', 'development', 'progress']
        }
        
        # Add synonyms for query terms
        query_words = query.lower().split()
        for word in query_words:
            if word in synonym_map:
                expanded_terms.update(synonym_map[word][:2])  # Limit synonyms
        
        if expanded_terms:
            # Construct expanded query (limit length)
            expansion = ' '.join(list(expanded_terms)[:4])
            expanded_query = f"{query} {expansion}"
            print(f"🔍 Query expanded: '{query}' → '{expanded_query[:80]}...'")
            return expanded_query
        
        return query
    
    def calculate_credibility_score(self, url: str, content: str) -> float:
        """Calculate source credibility based on multiple factors."""
        score = 0.5  # Base score
        
        # Domain-based scoring
        domain = url.split('/')[2].lower() if '/' in url else url.lower()
        for trusted_domain, domain_score in self.domain_credibility.items():
            if trusted_domain in domain:
                score = max(score, domain_score)
                break
        
        # Content quality indicators
        if content:
            content_lower = content.lower()
            
            # Length indicates thoroughness
            if len(content) > 1500:
                score += 0.1
            elif len(content) > 800:
                score += 0.05
            
            # Academic/research indicators
            academic_indicators = [
                r'\[?\d+\]?',  # Citations [1], [2]
                r'doi:',       # DOI references
                r'arxiv:',     # ArXiv papers
                r'isbn:',      # Books
                r'et al\.',    # Academic authorship
                r'abstract:',  # Research abstracts
                r'methodology', r'conclusion', r'findings'
            ]
            
            academic_count = sum(1 for pattern in academic_indicators 
                               if re.search(pattern, content_lower))
            score += min(academic_count * 0.03, 0.15)
            
            # Quality language indicators
            quality_terms = ['research', 'study', 'analysis', 'investigation', 
                           'experiment', 'evaluation', 'assessment', 'review']
            quality_count = sum(1 for term in quality_terms if term in content_lower)
            score += min(quality_count * 0.01, 0.08)
        
        return min(score, 1.0)
    
    def calculate_temporal_score(self, content: str, url: str) -> float:
        """Score content based on temporal relevance."""
        current_year = datetime.now().year
        
        # Look for year indicators
        year_patterns = [
            r'20(2[0-9])',  # 2020-2029
            r'(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+20(2[0-9])',
            r'\d{1,2}[/-]\d{1,2}[/-]20(2[0-9])'
        ]
        
        found_years = []
        for pattern in year_patterns:
            matches = re.findall(pattern, content)
            for match in matches:
                year_str = match[0] if isinstance(match, tuple) else match
                if year_str.isdigit():
                    year = int(f"20{year_str}" if len(year_str) == 2 else year_str)
                    if 2020 <= year <= current_year + 1:
                        found_years.append(year)
        
        if found_years:
            latest_year = max(found_years)
            years_old = current_year - latest_year
            
            # Temporal scoring
            if years_old <= 0:  # Current/future year
                return 1.0
            elif years_old <= 1:
                return 0.9
            elif years_old <= 2:
                return 0.7
            elif years_old <= 3:
                return 0.5
            else:
                return 0.3
        
        # Check URL for date indicators
        if any(str(year) in url for year in range(2023, current_year + 1)):
            return 0.8
        elif any(str(year) in url for year in range(2020, 2023)):
            return 0.6
        
        return 0.4  # Default for unknown date
    
    def detect_language(self, text: str) -> str:
        """Detect content language."""
        if LANGDETECT_AVAILABLE:
            try:
                return langdetect.detect(text)
            except:
                pass
        return "en"  # Default to English
    
    async def fetch_content_async(self, session: aiohttp.ClientSession, result: Dict) -> Optional[Source]:
        """Asynchronously fetch and process content."""
        url = result.get('href', '')
        title = result.get('title', 'Unknown')
        
        try:
            async with session.get(url, timeout=self.config.timeout) as response:
                if response.status != 200:
                    return None
                
                content_type = response.headers.get('content-type', '')
                if 'html' not in content_type.lower():
                    return None
                
                html = await response.text()
                soup = BeautifulSoup(html, 'html.parser')
                
                # Remove unwanted elements
                for tag in soup(['script', 'style', 'noscript', 'header', 'footer', 
                               'nav', 'aside', 'advertisement', 'ads']):
                    tag.extract()
                
                # Extract main content
                paragraphs = [p.get_text(' ', strip=True) for p in soup.find_all('p')]
                content = ' '.join([p for p in paragraphs if len(p) > 20])
                
                if not content.strip():
                    return None
                
                # Clean content
                content = re.sub(r'\s+', ' ', content).strip()
                
                # Calculate scores
                credibility_score = self.calculate_credibility_score(url, content)
                temporal_score = self.calculate_temporal_score(content, url)
                
                # Filter low-quality sources
                if credibility_score < self.config.min_credibility_score:
                    return None
                
                # Detect language
                language = self.detect_language(content[:500])
                
                domain = url.split('/')[2] if '/' in url else url
                
                return Source(
                    url=url,
                    title=title,
                    domain=domain,
                    content=content,
                    credibility_score=credibility_score,
                    temporal_score=temporal_score,
                    language=language
                )
                
        except Exception as e:
            print(f"⚠️  Failed to fetch {url}: {str(e)[:50]}...")
            return None
    
    async def gather_sources(self, query: str) -> List[Source]:
        """Gather sources asynchronously."""
        print(f"🔍 Searching for: {query}")
        
        # Search web
        try:
            with DDGS() as ddgs:
                search_results = list(ddgs.text(query, max_results=self.config.max_results))
        except Exception as e:
            print(f"❌ Search failed: {e}")
            return []
        
        print(f"📊 Found {len(search_results)} search results")
        
        # Fetch content asynchronously
        sources = []
        async with aiohttp.ClientSession() as session:
            tasks = [self.fetch_content_async(session, result) for result in search_results]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            for result in results:
                if isinstance(result, Source):
                    sources.append(result)
        
        print(f"✅ Successfully processed {len(sources)} high-quality sources")
        return sources
    
    def cluster_content(self, sources: List[Source]) -> List[Dict]:
        """Cluster content into semantic topics."""
        if not self.config.enable_clustering or len(sources) < 3:
            return []
        
        try:
            # Create embeddings
            contents = [source.content[:1000] for source in sources]
            embeddings = self.embedding_model.encode(contents)
            
            # Determine optimal cluster count
            n_clusters = min(4, max(2, len(sources) // 3))
            
            # Perform clustering
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(embeddings)
            
            # Group sources by cluster
            clusters = {}
            for i, label in enumerate(cluster_labels):
                if label not in clusters:
                    clusters[label] = []
                clusters[label].append(sources[i])
            
            # Create cluster summaries
            clustered_topics = []
            for cluster_id, cluster_sources in clusters.items():
                # Find most credible source as representative
                representative = max(cluster_sources, 
                                   key=lambda x: x.credibility_score * x.temporal_score)
                
                avg_credibility = np.mean([s.credibility_score for s in cluster_sources])
                avg_temporal = np.mean([s.temporal_score for s in cluster_sources])
                
                clustered_topics.append({
                    'cluster_id': cluster_id,
                    'topic_summary': representative.title[:100] + "...",
                    'sources_count': len(cluster_sources),
                    'avg_credibility': float(avg_credibility),
                    'avg_temporal': float(avg_temporal),
                    'representative_url': representative.url,
                    'representative_domain': representative.domain
                })
            
            # Sort by quality
            clustered_topics.sort(key=lambda x: x['avg_credibility'] * x['avg_temporal'], 
                                reverse=True)
            
            return clustered_topics
            
        except Exception as e:
            print(f"⚠️  Clustering failed: {e}")
            return []
    
    def generate_summary(self, sources: List[Source], query: str) -> Tuple[str, float]:
        """Generate intelligent summary with confidence scoring."""
        if not sources:
            return "No reliable sources found.", 0.0
        
        # Get content chunks
        all_chunks = []
        chunk_sources = []
        
        for source in sources:
            chunks = self._chunk_text(source.content)
            all_chunks.extend(chunks)
            chunk_sources.extend([source] * len(chunks))
        
        if not all_chunks:
            return "No content could be processed.", 0.0
        
        # Find most relevant chunks using embeddings
        query_embedding = self.embedding_model.encode([query])
        chunk_embeddings = self.embedding_model.encode(all_chunks)
        
        similarities = cosine_similarity(query_embedding, chunk_embeddings)[0]
        
        # Weight by source quality
        weighted_scores = []
        for i, sim in enumerate(similarities):
            source = chunk_sources[i]
            # Multi-factor weighting
            weight = (source.credibility_score * 0.4 + 
                     source.temporal_score * 0.3 + 
                     sim * 0.3)
            weighted_scores.append(weight)
        
        # Get top chunks
        top_indices = np.argsort(weighted_scores)[::-1][:self.config.top_passages]
        top_chunks = [all_chunks[i] for i in top_indices]
        top_scores = [weighted_scores[i] for i in top_indices]
        
        # Generate summary from top chunks
        summary_sentences = []
        for chunk in top_chunks:
            sentences = re.split(r'[.!?]+', chunk)
            for sentence in sentences:
                sentence = sentence.strip()
                if 40 <= len(sentence) <= 200:  # Good sentence length
                    summary_sentences.append(sentence)
                    if len(summary_sentences) >= self.config.summary_sentences:
                        break
            if len(summary_sentences) >= self.config.summary_sentences:
                break
        
        summary = '. '.join(summary_sentences) + '.'
        confidence = float(np.mean(top_scores)) if top_scores else 0.0
        
        return summary, confidence
    
    def _chunk_text(self, text: str) -> List[str]:
        """Break text into overlapping chunks for better context."""
        words = text.split()
        chunks = []
        overlap = self.config.chunk_size // 4  # 25% overlap
        
        for i in range(0, len(words), self.config.chunk_size - overlap):
            chunk = ' '.join(words[i:i + self.config.chunk_size])
            if len(chunk.strip()) > 100:  # Minimum chunk size
                chunks.append(chunk.strip())
        
        return chunks
    
    def analyze_temporal_insights(self, sources: List[Source]) -> Dict:
        """Analyze temporal patterns in sources."""
        if not sources:
            return {}
        
        temporal_scores = [s.temporal_score for s in sources]
        
        insights = {
            'avg_temporal_score': float(np.mean(temporal_scores)),
            'recent_sources': len([s for s in sources if s.temporal_score > 0.8]),
            'moderately_recent': len([s for s in sources if 0.5 < s.temporal_score <= 0.8]),
            'older_sources': len([s for s in sources if s.temporal_score <= 0.5]),
            'temporal_quality': 'high' if np.mean(temporal_scores) > 0.7 else 
                              'medium' if np.mean(temporal_scores) > 0.5 else 'low'
        }
        
        return insights
    
    async def research(self, query: str) -> ResearchResult:
        """Main research function with all advanced features."""
        print(f"\n🚀 Production Research Starting: '{query}'")
        print("=" * 60)
        
        # Check cache first
        cached_result = self._load_from_cache(query)
        if cached_result:
            return cached_result
        
        # Expand query intelligently
        refined_query = self.expand_query(query)
        
        # Gather sources
        sources = await self.gather_sources(refined_query)
        
        if not sources:
            return ResearchResult(
                query=query,
                refined_query=refined_query,
                summary="No reliable sources found for this query.",
                confidence_score=0.0,
                clustered_topics=[],
                sources=[],
                temporal_insights={},
                total_sources_processed=0
            )
        
        # Generate summary
        summary, confidence = self.generate_summary(sources, query)
        
        # Cluster content
        clustered_topics = self.cluster_content(sources)
        
        # Analyze temporal patterns
        temporal_insights = self.analyze_temporal_insights(sources)
        
        # Create result
        result = ResearchResult(
            query=query,
            refined_query=refined_query,
            summary=summary,
            confidence_score=confidence,
            clustered_topics=clustered_topics,
            sources=sources,
            temporal_insights=temporal_insights,
            total_sources_processed=len(sources)
        )
        
        # Cache result
        self._save_to_cache(query, result)
        
        return result
    
    def print_results(self, result: ResearchResult):
        """Print comprehensive, well-formatted results."""
        print(f"\n📊 PRODUCTION RESEARCH RESULTS")
        print("=" * 70)
        print(f"Query: {result.query}")
        if result.refined_query != result.query:
            print(f"Refined: {result.refined_query}")
        print(f"Confidence: {result.confidence_score:.1%}")
        print(f"Sources: {result.total_sources_processed}")
        
        print(f"\n💡 EXECUTIVE SUMMARY:")
        print(f"   {result.summary}")
        
        if result.clustered_topics:
            print(f"\n🎯 TOPIC CLUSTERS:")
            for i, topic in enumerate(result.clustered_topics, 1):
                print(f"   {i}. {topic['topic_summary']}")
                print(f"      • {topic['sources_count']} sources")
                print(f"      • Credibility: {topic['avg_credibility']:.2f}")
                print(f"      • Temporal: {topic['avg_temporal']:.2f}")
        
        print(f"\n🏆 TOP SOURCES:")
        # Sort by combined quality score
        sorted_sources = sorted(result.sources, 
                              key=lambda x: x.credibility_score * x.temporal_score, 
                              reverse=True)[:5]
        
        for i, source in enumerate(sorted_sources, 1):
            print(f"   {i}. {source.title[:70]}...")
            print(f"      • {source.domain}")
            print(f"      • Credibility: {source.credibility_score:.2f}")
            print(f"      • Temporal: {source.temporal_score:.2f}")
            print(f"      • Language: {source.language}")
        
        # Temporal insights
        if result.temporal_insights:
            insights = result.temporal_insights
            print(f"\n📈 TEMPORAL ANALYSIS:")
            print(f"   • Recent sources: {insights.get('recent_sources', 0)}")
            print(f"   • Moderately recent: {insights.get('moderately_recent', 0)}")
            print(f"   • Older sources: {insights.get('older_sources', 0)}")
            print(f"   • Overall temporal quality: {insights.get('temporal_quality', 'unknown')}")
        
        # Quality metrics
        if result.sources:
            avg_cred = np.mean([s.credibility_score for s in result.sources])
            unique_domains = len(set(s.domain for s in result.sources))
            
            print(f"\n📊 QUALITY METRICS:")
            print(f"   • Average credibility: {avg_cred:.3f}")
            print(f"   • Unique domains: {unique_domains}")
            print(f"   • Topic clusters: {len(result.clustered_topics)}")


async def main():
    """Production demo of the advanced research agent."""
    # Configure for production use
    config = AgentConfig(
        max_results=15,
        enable_clustering=True,
        enable_temporal_scoring=True,
        enable_caching=True,
        min_credibility_score=0.4
    )
    
    agent = ProductionResearchAgent(config)
    
    # Production-ready queries
    queries = [
        "Latest developments in AI agents 2024",
        "Retrieval augmented generation best practices",
        "Multimodal AI systems recent advances"
    ]
    
    # Run research
    query = queries[0]  # Change index or use custom query
    result = await agent.research(query)
    agent.print_results(result)


if __name__ == "__main__":
    asyncio.run(main())