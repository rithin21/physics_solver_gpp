/**
 * Response shapes of the FastAPI backend.
 *
 * Mirror calcmate.models.Solution.to_jsonable() exactly — if that method
 * changes, this file must change with it.
 */

export interface SolutionStep {
  equation_node: string;
  law_node: string;
  equation: string;
  substitution: Record<string, number>;
  solved_symbol: string;
  value: number;
  unit: string;
}

export interface PhaseTrace {
  /** A calcmate.phases.Phase value, e.g. "4a_trigger_constraints". */
  phase: string;
  status: "ok" | "blocked" | "skipped" | string;
  detail: string;
}

export interface RetrievedCase {
  case_id: string;
  score: number;
  constraints_fired: string[];
  equations_used: string[];
  law_nodes: string[];
}

export interface UnitValidation {
  expected_unit: string;
  actual_unit: string;
  is_valid: boolean;
  message: string;
}

export interface Quantity {
  symbol: string;
  value: number;
  unit: string;
  source_text: string;
}

export interface Solution {
  extraction: {
    raw_text: string;
    target: string;
    domain_hint: string;
    trigger_phrases: string[];
    quantities: Record<string, Quantity>;
    /** Variable acceleration: function kind -> expression in t (SI). */
    functions?: Record<string, string>;
  };
  applied_constraints: string[];
  steps: SolutionStep[];
  answer: { symbol: string; value: number | null; unit: string };
  law_nodes: string[];
  narration: string;
  retrieved_cases: RetrievedCase[];
  unit_validation: UnitValidation | null;
  phase_trace: PhaseTrace[];
  was_under_constrained: boolean;
  was_contradiction: boolean;
  was_unresolved: boolean;
  fallback_case_id: string | null;
  diagnosis: Diagnosis | null;
  attempt_id?: string;
}

/** A graph symbol with its student-facing name. */
export interface NamedSymbol {
  symbol: string;
  name: string;
}

export interface EquationInfo {
  id: string;
  name: string;
  expression: string;
  symbols: string[];
  law: { id: string; name: string } | null;
}

export type DiagnosisKnown = NamedSymbol & {
  value: number;
  unit: string;
  source: "given" | "implied";
  constraint: string | null;
};

export type CandidateEquation = EquationInfo & { usable: boolean; missing: NamedSymbol[] };

/**
 * The graph traversal behind an unresolved attempt
 * (calcmate/reasoning/diagnosis.py, UnsolvableDiagnoser.diagnose).
 */
export interface Diagnosis {
  target: NamedSymbol;
  knowns: DiagnosisKnown[];
  constraints_fired: { id: string; name: string }[];
  derived: (NamedSymbol & { equation: EquationInfo })[];
  candidate_equations: CandidateEquation[];
  suggestions: NamedSymbol[][];
  target_reachable: boolean;
}
