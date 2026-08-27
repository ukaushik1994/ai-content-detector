// AI Content Detector — Apify Actor
// Detects AI-generated text using statistical heuristics.
// No external API needed — runs entirely on-device for privacy.

import { Actor } from 'apify';

await Actor.init();
const input = await Actor.getInput() || {};
const { text, threshold = 0.5 } = input;

if (!text || typeof text !== 'string') {
  await Actor.pushData({ error: 'Missing or invalid "text" input field.' });
  await Actor.exit();
  process.exit(0);
}

// ---------- Heuristic Analysis ----------

function analyzeText(text) {
  const results = {
    wordCount: 0,
    sentenceCount: 0,
    avgWordsPerSentence: 0,
    vocabularyRichness: 0,
    repetitionScore: 0,
    punctuationVariety: 0,
    formalityScore: 0,
    burstiness: 0,
    perplexityEstimate: 0,
  };

  const words = text.toLowerCase().match(/\b[a-z]+\b/g) || [];
  const sentences = text.split(/[.!?]+/).filter(s => s.trim().length > 0);
  const uniqueWords = new Set(words);

  results.wordCount = words.length;
  results.sentenceCount = sentences.length;
  results.avgWordsPerSentence = sentences.length > 0 ? words.length / sentences.length : 0;
  results.vocabularyRichness = words.length > 0 ? uniqueWords.size / words.length : 0;

  // Repetition: count repeated phrases (bigrams)
  const bigrams = {};
  for (let i = 0; i < words.length - 1; i++) {
    const bg = `${words[i]} ${words[i+1]}`;
    bigrams[bg] = (bigrams[bg] || 0) + 1;
  }
  const repeatedBigrams = Object.values(bigrams).filter(c => c > 2).length;
  results.repetitionScore = words.length > 0 ? repeatedBigrams / words.length : 0;

  // Punctuation variety
  const puncts = text.match(/[.,;:!?'"()\-—]/g) || [];
  const uniquePuncts = new Set(puncts);
  results.punctuationVariety = uniquePuncts.size / 14; // 14 common punctuation marks

  // Formality: formal words ratio
  const formalWords = ['furthermore', 'moreover', 'consequently', 'nevertheless', 'however', 'therefore', 'additionally', 'subsequently', 'accordingly', 'hence', 'thus', 'indeed', 'notwithstanding', 'whereby', 'thereof', 'herein', 'aforementioned'];
  const formalCount = words.filter(w => formalWords.includes(w)).length;
  results.formalityScore = words.length > 0 ? formalCount / words.length : 0;

  // Burstiness: variance in sentence length
  if (sentences.length > 1) {
    const lengths = sentences.map(s => s.trim().split(/\s+/).length);
    const mean = lengths.reduce((a, b) => a + b, 0) / lengths.length;
    const variance = lengths.reduce((sum, l) => sum + Math.pow(l - mean, 2), 0) / lengths.length;
    results.burstiness = Math.sqrt(variance);
  }

  // Perplexity estimate (simplified)
  // AI text tends to have lower perplexity (more predictable)
  // Human text has higher perplexity (more surprising word choices)
  const avgWordLen = words.reduce((sum, w) => sum + w.length, 0) / (words.length || 1);
  results.perplexityEstimate = (results.vocabularyRichness * 0.3 + results.burstiness * 0.05 + avgWordLen * 0.1) * 100;

  return results;
}

function detectAI(text, stats) {
  let aiScore = 0;
  const suspiciousPassages = [];

  // 1. Low vocabulary richness → AI
  if (stats.vocabularyRichness < 0.4) {
    aiScore += 0.25;
  } else if (stats.vocabularyRichness < 0.5) {
    aiScore += 0.1;
  }

  // 2. Very uniform sentence length → AI (low burstiness)
  if (stats.burstiness < 2 && stats.sentenceCount > 3) {
    aiScore += 0.2;
  }

  // 3. High formality → AI
  if (stats.formalityScore > 0.05) {
    aiScore += 0.15;
  }

  // 4. Repetitive bigrams → AI
  if (stats.repetitionScore > 0.01) {
    aiScore += 0.15;
  }

  // 5. Very low punctuation variety → AI
  if (stats.punctuationVariety < 0.2 && stats.wordCount > 50) {
    aiScore += 0.1;
  }

  // 6. Average sentence length very consistent (15-25 words) → AI
  if (stats.avgWordsPerSentence >= 15 && stats.avgWordsPerSentence <= 25 && stats.burstiness < 3) {
    aiScore += 0.15;
  }

  // Find suspicious passages (sentences with formal transition words)
  const sentences = text.split(/[.!?]+/).filter(s => s.trim().length > 0);
  const aiPhrases = ['it is important to note', 'in conclusion', 'to summarize', 'first and foremost', 'moreover', 'furthermore', 'in addition', 'as a result', 'consequently', 'nevertheless', 'on the other hand', 'in today\'s digital age', 'rapidly evolving', 'ever-changing landscape', 'plays a crucial role', 'shed light on', 'pivotal', 'underscore', 'comprehensive', 'multifaceted'];

  for (const sentence of sentences) {
    const lower = sentence.toLowerCase();
    for (const phrase of aiPhrases) {
      if (lower.includes(phrase)) {
        suspiciousPassages.push(sentence.trim().slice(0, 150));
        break;
      }
    }
  }

  // Bonus for suspicious passages
  if (suspiciousPassages.length > 0) {
    aiScore += Math.min(0.2, suspiciousPassages.length * 0.05);
  }

  return {
    aiProbability: Math.min(1, Math.max(0, aiScore)),
    suspiciousPassages: suspiciousPassages.slice(0, 10),
  };
}

const stats = analyzeText(text);
const detection = detectAI(text, stats);

const isAiGenerated = detection.aiProbability >= threshold;
const confidence = detection.aiProbability > 0.7 ? 'high' : detection.aiProbability > 0.4 ? 'medium' : 'low';

await Actor.pushData({
  isAiGenerated,
  aiProbability: Number(detection.aiProbability.toFixed(3)),
  confidence,
  suspiciousPassages: detection.suspiciousPassages,
  stats: {
    wordCount: stats.wordCount,
    sentenceCount: stats.sentenceCount,
    avgWordsPerSentence: Number(stats.avgWordsPerSentence.toFixed(1)),
    vocabularyRichness: Number(stats.vocabularyRichness.toFixed(3)),
    burstiness: Number(stats.burstiness.toFixed(2)),
    formalityScore: Number(stats.formalityScore.toFixed(4)),
    repetitionScore: Number(stats.repetitionScore.toFixed(4)),
    perplexityEstimate: Number(stats.perplexityEstimate.toFixed(2)),
  },
  threshold,
  analyzedAt: new Date().toISOString(),
});

console.log(`AI probability: ${(detection.aiProbability * 100).toFixed(1)}% (${confidence} confidence) — ${isAiGenerated ? 'AI-GENERATED' : 'LIKELY HUMAN'}`);

await Actor.exit();