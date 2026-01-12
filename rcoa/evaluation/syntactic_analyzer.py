#!/usr/bin/env python3
"""
Syntactic Pattern Analyzer for Korean Classical Literature

Automatically detects three syntactic patterns:
1. 생략 (Omission): Missing subjects/objects
2. 병렬 (Parallelism): Repeated structures
3. 중첩 (Nesting): Embedded clauses

Uses rule-based regex patterns (no manual annotation needed)
"""

import re
from typing import Dict, List, Any
import numpy as np


class SyntacticPatternAnalyzer:
    """
    Detect Korean syntactic patterns in classical literature

    Patterns:
    - 생략 (Omission): Subject/object omission
    - 병렬 (Parallelism): Parallel structures (coordinated phrases)
    - 중첩 (Nesting): Embedded/nested clauses

    Usage:
        analyzer = SyntacticPatternAnalyzer()
        result = analyzer.analyze_text("맹자께서 말씀하시되...")
        print(result['overall_complexity'])  # 0-1 score
    """

    def __init__(self):
        """Initialize pattern matchers"""
        self._init_omission_patterns()
        self._init_parallelism_patterns()
        self._init_nesting_patterns()

    def _init_omission_patterns(self):
        """Initialize omission detection patterns"""
        self.omission_patterns = [
            # Subject omission: Sentence without subject markers (이/가/은/는)
            r'^[^이가은는께서]{5,}[하였다|했다|이다|되다]',

            # Object omission: Verb without object markers (을/를)
            r'[^을를]{3,}\s*[하였다|했다|보았다|되었다]',

            # Predicate omission (common in classical Korean)
            r'[，。]\s*[이가은는]\s*[，。]',
        ]

        # Subject marker regex for density calculation
        self.subject_marker_pattern = r'[이가은는께서]'
        self.object_marker_pattern = r'[을를]'

    def _init_parallelism_patterns(self):
        """Initialize parallelism detection patterns"""
        self.parallelism_patterns = [
            # Coordinated endings: -고, -며, -하고
            r'(\S+고)\s+(\S+고)',
            r'(\S+며)\s+(\S+며)',
            r'(\S+하고)\s+(\S+하고)',

            # Parallel structures: A는 B요, C는 D이다
            r'(\S+는\s+\S+[이요|이며|이고])',

            # Chinese-style parallelism: A...B, C...D
            r'([一-龥]+[，、])\s*([一-龥]+[，。])',

            # Repeated verb patterns
            r'([가-힣]+하였다)\s+([가-힣]+하였다)',
        ]

        # Comma separators (indicate parallel items)
        self.comma_pattern = r'[，,、]'

    def _init_nesting_patterns(self):
        """Initialize nesting detection patterns"""
        self.nesting_patterns = [
            # Relative clauses (adnominal endings): -는, -은, -ㄴ
            r'[가-힣]+[는은ㄴ]\s+[가-힣]+[이가]',

            # Embedded clauses: -다고, -라고, -하여
            r'[가-힣]+[다고라고]\s+[가-힣]+[하였다|말하였다]',

            # Quote nesting (Chinese classical)
            r'云[\'""]',
            r'曰[\'""]',

            # Korean quote nesting
            r'[가-힣]+하되',
            r'이르기를',

            # Complex predicate nesting
            r'[가-힣]+하여\s+[가-힣]+하[였다|니다]',
        ]

        # Bracket nesting indicators
        self.bracket_patterns = [
            r'\(',
            r'\[',
            r'「',
            r'『',
        ]

        # Quote depth indicators (classical Chinese)
        self.quote_indicators = r'[云曰]'

    def detect_omission(self, text: str) -> Dict[str, Any]:
        """
        Detect omission patterns (생략)

        Args:
            text: Input text (Korean/Chinese)

        Returns:
            Dictionary with:
            - has_omission: bool
            - omission_count: int
            - patterns_found: List[str]
            - complexity_score: float (0-1)
            - marker_density: float
        """
        count = 0
        patterns_found = []

        # Check explicit omission patterns
        for pattern in self.omission_patterns:
            matches = re.findall(pattern, text)
            if matches:
                count += len(matches)
                patterns_found.extend([m[:30] + '...' if len(m) > 30 else m
                                      for m in matches])

        # Calculate marker density (lower = more omission)
        text_length = len(text)
        if text_length == 0:
            return {
                'has_omission': False,
                'omission_count': 0,
                'patterns_found': [],
                'complexity_score': 0.0,
                'marker_density': 0.0
            }

        subject_markers = len(re.findall(self.subject_marker_pattern, text))
        object_markers = len(re.findall(self.object_marker_pattern, text))

        # Marker density per 10 characters
        subject_density = (subject_markers / text_length) * 10
        object_density = (object_markers / text_length) * 10
        marker_density = (subject_density + object_density) / 2

        # Low marker density = high omission complexity
        # Threshold: < 0.5 markers per 10 chars = high omission
        complexity_from_density = max(0, 1 - marker_density * 2)

        # Pattern count contributes to complexity
        complexity_from_patterns = min(1.0, count * 0.2)

        # Combined complexity score (0-1)
        complexity_score = (complexity_from_density * 0.6 +
                           complexity_from_patterns * 0.4)

        return {
            'has_omission': count > 0 or marker_density < 0.5,
            'omission_count': count,
            'patterns_found': patterns_found[:5],  # Limit output
            'complexity_score': complexity_score,
            'marker_density': marker_density,
            'subject_marker_count': subject_markers,
            'object_marker_count': object_markers
        }

    def detect_parallelism(self, text: str) -> Dict[str, Any]:
        """
        Detect parallel structures (병렬)

        Args:
            text: Input text

        Returns:
            Dictionary with:
            - has_parallelism: bool
            - parallelism_count: int
            - comma_count: int
            - patterns_found: List[str]
            - complexity_score: float (0-1)
        """
        count = 0
        patterns_found = []

        # Check parallelism patterns
        for pattern in self.parallelism_patterns:
            matches = re.findall(pattern, text)
            if matches:
                # Each match is a tuple of captured groups
                count += len(matches)
                for match in matches:
                    if isinstance(match, tuple):
                        pattern_str = ' | '.join(match)
                    else:
                        pattern_str = str(match)
                    patterns_found.append(pattern_str[:50])

        # Count commas (parallel item separators)
        comma_count = len(re.findall(self.comma_pattern, text))

        # Complexity score
        # More parallel structures = higher complexity
        parallel_complexity = min(1.0, count * 0.15)
        comma_complexity = min(1.0, comma_count * 0.05)

        complexity_score = parallel_complexity + comma_complexity * 0.5
        complexity_score = min(1.0, complexity_score)

        return {
            'has_parallelism': count > 0 or comma_count >= 2,
            'parallelism_count': count,
            'comma_count': comma_count,
            'patterns_found': patterns_found[:5],
            'complexity_score': complexity_score
        }

    def detect_nesting(self, text: str) -> Dict[str, Any]:
        """
        Detect nested structures (중첩)

        Args:
            text: Input text

        Returns:
            Dictionary with:
            - has_nesting: bool
            - nesting_count: int
            - quote_depth: int
            - bracket_depth: int
            - patterns_found: List[str]
            - complexity_score: float (0-1)
        """
        count = 0
        patterns_found = []

        # Check nesting patterns
        for pattern in self.nesting_patterns:
            matches = re.findall(pattern, text)
            if matches:
                count += len(matches)
                patterns_found.extend([m[:40] + '...' if len(m) > 40 else m
                                      for m in matches])

        # Count quote depth (云, 曰)
        quote_depth = len(re.findall(self.quote_indicators, text))

        # Count bracket depth
        bracket_depth = 0
        for bracket_pattern in self.bracket_patterns:
            bracket_depth += len(re.findall(bracket_pattern, text))

        # Total nesting indicators
        total_nesting = count + quote_depth + bracket_depth

        # Complexity score
        # More nesting = higher complexity
        pattern_complexity = min(1.0, count * 0.2)
        quote_complexity = min(1.0, quote_depth * 0.15)
        bracket_complexity = min(1.0, bracket_depth * 0.1)

        complexity_score = (pattern_complexity * 0.5 +
                           quote_complexity * 0.3 +
                           bracket_complexity * 0.2)

        return {
            'has_nesting': total_nesting > 0,
            'nesting_count': count,
            'quote_depth': quote_depth,
            'bracket_depth': bracket_depth,
            'patterns_found': patterns_found[:5],
            'complexity_score': complexity_score
        }

    def analyze_text(self, text: str) -> Dict[str, Any]:
        """
        Complete syntactic analysis of text

        Args:
            text: Input text

        Returns:
            Dictionary with:
            - omission: Dict (results from detect_omission)
            - parallelism: Dict (results from detect_parallelism)
            - nesting: Dict (results from detect_nesting)
            - overall_complexity: float (0-1)
            - dominant_pattern: str
        """
        omission = self.detect_omission(text)
        parallelism = self.detect_parallelism(text)
        nesting = self.detect_nesting(text)

        # Overall complexity (weighted average)
        overall_complexity = (
            omission['complexity_score'] * 0.3 +
            parallelism['complexity_score'] * 0.3 +
            nesting['complexity_score'] * 0.4
        )

        # Determine dominant pattern
        scores = {
            'omission': omission['complexity_score'],
            'parallelism': parallelism['complexity_score'],
            'nesting': nesting['complexity_score']
        }
        dominant_pattern = max(scores, key=scores.get)

        return {
            'omission': omission,
            'parallelism': parallelism,
            'nesting': nesting,
            'overall_complexity': overall_complexity,
            'dominant_pattern': dominant_pattern,
            'text_length': len(text)
        }

    def analyze_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Analyze multiple texts

        Args:
            texts: List of texts

        Returns:
            List of analysis results
        """
        return [self.analyze_text(text) for text in texts]

    def get_complexity_statistics(self, analyses: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get statistics across multiple analyses

        Args:
            analyses: List of analysis results from analyze_batch

        Returns:
            Dictionary with statistics
        """
        if not analyses:
            return {}

        overall_scores = [a['overall_complexity'] for a in analyses]
        omission_scores = [a['omission']['complexity_score'] for a in analyses]
        parallelism_scores = [a['parallelism']['complexity_score'] for a in analyses]
        nesting_scores = [a['nesting']['complexity_score'] for a in analyses]

        return {
            'overall': {
                'mean': np.mean(overall_scores),
                'std': np.std(overall_scores),
                'min': np.min(overall_scores),
                'max': np.max(overall_scores),
                'median': np.median(overall_scores)
            },
            'omission': {
                'mean': np.mean(omission_scores),
                'std': np.std(omission_scores)
            },
            'parallelism': {
                'mean': np.mean(parallelism_scores),
                'std': np.std(parallelism_scores)
            },
            'nesting': {
                'mean': np.mean(nesting_scores),
                'std': np.std(nesting_scores)
            },
            'pattern_distribution': {
                'omission': sum(1 for a in analyses
                               if a['dominant_pattern'] == 'omission'),
                'parallelism': sum(1 for a in analyses
                                  if a['dominant_pattern'] == 'parallelism'),
                'nesting': sum(1 for a in analyses
                              if a['dominant_pattern'] == 'nesting')
            }
        }


if __name__ == "__main__":
    # Test the analyzer
    analyzer = SyntacticPatternAnalyzer()

    # Test cases
    test_texts = [
        # Omission example (subject omitted)
        "말씀하시되 인자는 산을 좋아하고 지자는 물을 좋아한다.",

        # Parallelism example (parallel structure)
        "공자께서 말씀하시되, 맹자께서 이르시되, 증자께서 답하시되...",

        # Nesting example (embedded clause)
        "맹자께서 말씀하시기를 '공자께서 이르시되 인의예지가 사람의 본성이라' 하셨다.",

        # Chinese classical (high nesting)
        "子曰'學而時習之，不亦說乎？有朋自遠方來，不亦樂乎？'",
    ]

    print("="*70)
    print("Syntactic Pattern Analyzer Test")
    print("="*70)

    for i, text in enumerate(test_texts, 1):
        print(f"\n[Test {i}] {text[:50]}...")
        result = analyzer.analyze_text(text)

        print(f"  Overall Complexity: {result['overall_complexity']:.3f}")
        print(f"  Dominant Pattern: {result['dominant_pattern']}")
        print(f"  - Omission: {result['omission']['complexity_score']:.3f}")
        print(f"  - Parallelism: {result['parallelism']['complexity_score']:.3f}")
        print(f"  - Nesting: {result['nesting']['complexity_score']:.3f}")

    # Batch statistics
    print("\n" + "="*70)
    print("Batch Statistics")
    print("="*70)

    analyses = analyzer.analyze_batch(test_texts)
    stats = analyzer.get_complexity_statistics(analyses)

    print(f"Overall Complexity: {stats['overall']['mean']:.3f} ± {stats['overall']['std']:.3f}")
    print(f"Pattern Distribution:")
    print(f"  - Omission: {stats['pattern_distribution']['omission']}")
    print(f"  - Parallelism: {stats['pattern_distribution']['parallelism']}")
    print(f"  - Nesting: {stats['pattern_distribution']['nesting']}")

    print("\n✓ Syntactic Pattern Analyzer test complete!")
