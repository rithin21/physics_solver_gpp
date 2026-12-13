# CalcMate architecture (state as of 2026-12-13)

Diagrams are Mermaid: they render on GitHub, and in VS Code with a Mermaid-capable
Markdown preview (e.g. the "Markdown Preview Mermaid Support" extension).

1. [Layers](#1-layers) - what talks to what
2. [Runtime classes](#2-runtime-classes) - the live solve path
3. [Solving engines](#3-solving-engines) - one strategy per problem shape
4. [Sequence: one question](#4-sequence-one-question)
5. [State: one solve attempt](#5-state-one-solve-attempt)
6. [Offline pipelines](#6-offline-pipelines) - dataset import, GNN training, evaluation
7. [Where each SOLID principle shows up](#7-where-each-solid-principle-shows-up)

---

## 1. Layers

The LLM is boxed into the two outer boundaries; everything between them is
deterministic code over the knowledge graph.

```mermaid
flowchart LR
    subgraph L1["Layer 1 - extraction (LLM boundary)"]
        EX["DSPyPhysicsExtractor<br/>raw facts only"] --> NORM["ExtractionNormalizer<br/>+ recovery rules"]
    end
    subgraph L2["Layer 2 - deterministic reasoning"]
        SI["SI normalization"] --> REAS["PhysicsReasoner<br/>constraints + SolvingEngine"]
        REAS -- "fails" --> FB["Case fallback<br/>retrieval + borrow / compose"]
        REAS --> VER["DimensionalVerifier"]
        FB --> VER
    end
    subgraph L3["Layer 3 - narration (LLM boundary)"]
        NAR["Narrator<br/>LLM -> faithful? -> template"]
    end
    KG[("Knowledge graph<br/>data/kinematics_graph.json")]
    CASES[("Solved cases<br/>data/cases/")]
    NORM --> SI
    VER --> NAR --> OUT["Solution JSON<br/>(FastAPI / React)"]
    KG -.-> REAS
    KG -.-> FB
    CASES -.-> FB
```

---

## 2. Runtime classes

`CalcMatePipeline` runs one stage object per phase; every stage reads and writes
the shared `SolveContext`. All collaborators are built in one place
(`pipeline/factory.py`, the composition root) and depend on protocols.

```mermaid
classDiagram
    direction LR

    class CalcMatePipeline {
        +solve(text) Solution
    }
    class SolveContext {
        +text
        +trace
        +problem
        +reasoning
        +graph_error
        +retrieved_cases
        +fallback_case_id
        +narration
        +graph_failed() bool
    }
    class ExtractionStage {
        +run(ctx)
    }
    class GraphSolvingStage {
        +run(ctx)
    }
    class CaseFallbackStage {
        +run(ctx)
    }
    class OutputUnitStage {
        +run(ctx)
    }
    class NarrationStage {
        +run(ctx)
    }
    class ResultStage {
        +resolved(ctx) Solution
        +unresolved(ctx) Solution
    }
    class LoggingStage {
        +run(solution, ctx)
    }

    CalcMatePipeline *-- ExtractionStage
    CalcMatePipeline *-- GraphSolvingStage
    CalcMatePipeline *-- CaseFallbackStage
    CalcMatePipeline *-- OutputUnitStage
    CalcMatePipeline *-- NarrationStage
    CalcMatePipeline *-- ResultStage
    CalcMatePipeline *-- LoggingStage
    CalcMatePipeline ..> SolveContext : creates

    class Extractor {
        <<interface>>
        +extract(text) ExtractedProblem
    }
    class DSPyPhysicsExtractor
    Extractor <|.. DSPyPhysicsExtractor
    ExtractionStage --> Extractor

    class PhysicsReasoner {
        +solve(problem, retrieved) ReasoningResult
        +resolve_domain()
        +resolve_constraints()
        +validate_units()
        +diagnose_unsolvable()
    }
    GraphSolvingStage --> PhysicsReasoner
    class ConstraintResolver {
        +resolve(problem, cases) ConstraintState
    }
    class ConstraintSource {
        <<interface>>
        +apply(problem, state, cases)
    }
    class TriggerPhraseConstraints
    class CaseSuggestedConstraints
    class MetaRuleConstraints
    ConstraintSource <|.. TriggerPhraseConstraints
    ConstraintSource <|.. CaseSuggestedConstraints
    ConstraintSource <|.. MetaRuleConstraints
    ConstraintResolver o-- ConstraintSource
    PhysicsReasoner --> ConstraintResolver
    class SolvingEngine {
        <<interface>>
    }
    PhysicsReasoner o-- SolvingEngine : picks one
    class SolutionPathSelector
    class DimensionalVerifier
    PhysicsReasoner --> SolutionPathSelector
    PhysicsReasoner --> DimensionalVerifier

    class CaseRetriever {
        <<interface>>
        +retrieve(problem, top_k)
    }
    class VotingRetriever {
        <<interface>>
        +vote(problem) Vote
        +cases_from_vote(vote, k)
    }
    CaseRetriever <|-- VotingRetriever
    class TfidfCaseRetriever
    class FaissCaseRetriever
    class InMemoryCaseRetriever
    class GnnCaseRetriever
    CaseRetriever <|.. TfidfCaseRetriever
    CaseRetriever <|.. FaissCaseRetriever
    CaseRetriever <|.. InMemoryCaseRetriever
    VotingRetriever <|.. GnnCaseRetriever
    GnnCaseRetriever --> CaseVoter
    class CaseVoter {
        +vote(problem) Vote
    }
    CaseFallbackStage --> CaseRetriever
    CaseFallbackStage --> CaseFallbackSolver
    CaseFallbackStage --> DimensionalVerifier

    class CaseFallbackSolver {
        +solve(problem, retrieved, trace, vote) FallbackResult
        +candidate_case_ids(retrieved)
    }
    class VoteRecipeComposer {
        +compose(problem, vote, trace)
    }
    class Node2VecCandidates {
        +ordered(retrieved, ids)
    }
    class CaseMethodBorrower {
        +try_case(problem, case)
    }
    class RecipeComposer {
        +compose(problem, part_scores, ids)
    }
    CaseFallbackSolver *-- VoteRecipeComposer
    CaseFallbackSolver *-- Node2VecCandidates
    CaseFallbackSolver *-- CaseMethodBorrower
    VoteRecipeComposer --> RecipeComposer

    class Narrator {
        +narrate(problem, constraints, steps) str
    }
    class NarrationStrategy {
        <<interface>>
    }
    class LLMNarration
    class TemplateNarration
    NarrationStrategy <|.. LLMNarration
    NarrationStrategy <|.. TemplateNarration
    Narrator o-- NarrationStrategy : chain
    NarrationStage --> Narrator

    class AttemptLogger {
        <<interface>>
        +record(log)
    }
    class NoopAttemptLogger
    AttemptLogger <|.. NoopAttemptLogger
    LoggingStage --> AttemptLogger
```

Equation gating is a Specification: `EquationGate` ANDs small rule objects,
each answering "is this equation physically valid here?"

```mermaid
classDiagram
    class EquationGate {
        +allows(equation, fired, quantities) bool
    }
    class EquationRule {
        <<interface>>
        +allows(equation, fired, quantities) bool
    }
    class RequiresConstraintRule
    class UniformMotionOnlyRule
    class ReturnsToLaunchHeightRule
    note for RequiresConstraintRule "time-of-flight needs a projectile or upward-throw constraint"
    note for UniformMotionOnlyRule "s = v t only when the velocity cannot change"
    note for ReturnsToLaunchHeightRule "time-of-flight only when it lands at launch height"
    EquationRule <|.. RequiresConstraintRule
    EquationRule <|.. UniformMotionOnlyRule
    EquationRule <|.. ReturnsToLaunchHeightRule
    EquationGate o-- EquationRule
```

---

## 3. Solving engines

Phase 5 is a Strategy chosen by the problem's *shape*. Every engine can both
**solve** (numbers) and describe its **structure** (the chain, no numbers). The
WL structure maps draw `structure()`, so "how the app solves it" and "what the
GNN compares" can never drift apart.

```mermaid
classDiagram
    class SolvingEngine {
        <<interface>>
        +handles(problem) bool
        +solve(problem, fired, trace) list
        +structure(problem, fired) StructuralChain
    }
    class AlgebraicEngine
    class CalculusEngine
    class MultiPhaseEngine
    note for AlgebraicEngine "graph equations by forward chaining; handles everything, so it is tried last"
    note for CalculusEngine "a function of t: differentiate, integrate, roots"
    note for MultiPhaseEngine "successive stages: SUVAT per phase, continuity, totals"
    SolvingEngine <|.. AlgebraicEngine
    SolvingEngine <|.. CalculusEngine
    SolvingEngine <|.. MultiPhaseEngine

    class ForwardChainingSolver {
        +solve(problem, equations, fired, trace)
    }
    class SympyEquationSolver {
        +solve(equation, attrs, quantities, target)
    }
    class EquationGate
    AlgebraicEngine --> ForwardChainingSolver
    ForwardChainingSolver --> SympyEquationSolver
    ForwardChainingSolver --> EquationGate
    class CalculusSolver {
        +plan(functions, known, target)
        +execute(steps, functions, values)
    }
    CalculusEngine --> CalculusSolver
    class MultiPhaseSolver {
        +solve(problem)
    }
    MultiPhaseEngine --> MultiPhaseSolver
    MultiPhaseSolver --> ForwardChainingSolver

    class StructuralChain {
        +steps
        +extra_given
    }
    class StructuralStep {
        +relation
        +law
        +inputs
        +output
    }
    StructuralChain *-- StructuralStep
    SolvingEngine ..> StructuralChain : structure()

    class PhysicsReasoner
    class wl_graph {
        <<module>>
        +problem_to_wl_graph()
        +case_to_wl_graph()
    }
    class ReferenceSolver {
        +solve(text, givens, target)
    }
    note for ReferenceSolver "dataset importer: labels cases with the app's own recipes"
    PhysicsReasoner --> SolvingEngine : solve()
    wl_graph --> SolvingEngine : structure()
    ReferenceSolver --> SolvingEngine : solve()
```

---

## 4. Sequence: one question

```mermaid
sequenceDiagram
    autonumber
    actor Student
    participant API as FastAPI server
    participant P as CalcMatePipeline
    participant X as ExtractionStage
    participant G as GraphSolvingStage
    participant R as PhysicsReasoner
    participant E as SolvingEngine
    participant F as CaseFallbackStage
    participant RT as CaseRetriever
    participant FS as CaseFallbackSolver
    participant N as NarrationStage
    participant RS as ResultStage

    Student->>API: question text
    API->>P: solve(text)
    P->>X: run(ctx)
    X->>X: LLM extract raw facts, normalize, convert to SI
    P->>G: run(ctx)
    G->>R: solve(problem)
    R->>R: 3 domain check, 4a-4c constraints
    R->>E: select_engine(problem).solve()
    alt solved
        E-->>R: steps
        R->>R: 6 path selection, 7 dimensional check
        R-->>G: ReasoningResult
    else ReasoningError
        R-->>G: error + partial trace
        G-->>P: ctx.graph_error set
        P->>F: run(ctx)
        F->>RT: retrieve / vote(problem)
        RT-->>F: similar cases (+ vote)
        F->>FS: solve(problem, cases, vote)
        FS-->>F: borrowed or composed result, or none
        F->>F: 5c verify again
    end
    alt ctx.reasoning set
        P->>P: 7b output unit
        P->>N: run(ctx) - narrate verified steps
        P->>RS: resolved(ctx)
    else no verified answer
        P->>RS: unresolved(ctx) - diagnosis + explanation
    end
    P->>P: 9 log attempt
    P-->>API: Solution (answer, steps, phase trace)
    API-->>Student: JSON
```

---

## 5. State: one solve attempt

What a `SolveContext` goes through. A wrong answer is never emitted: every
path to *Resolved* passes a dimensional verification.

```mermaid
stateDiagram-v2
    [*] --> Extracted : ExtractionStage
    Extracted --> Normalized : 1b SI conversion
    Normalized --> Constrained : 3 domain + 4a-4c constraints

    state graph_solver <<choice>>
    Constrained --> graph_solver : 4d + 5 engine
    graph_solver --> GraphSolved : steps found and verified (6, 7)
    graph_solver --> GraphFailed : ReasoningError

    GraphFailed --> Retrieved : 2 retrieval (deferred)
    state fallback <<choice>>
    Retrieved --> fallback : 5b
    fallback --> Composed : GNN vote -> RecipeComposer
    fallback --> Borrowed : similar case's method
    fallback --> Unresolved : nothing fits
    Composed --> FallbackVerified : 5c passes
    Borrowed --> FallbackVerified : 5c passes
    Composed --> Unresolved : 5c fails
    Borrowed --> Unresolved : 5c fails

    GraphSolved --> Resolved
    FallbackVerified --> Resolved
    Resolved --> Narrated : 7b unit, 8 narration
    Narrated --> Logged
    Unresolved --> Logged : 5d diagnosis + explanation
    Logged --> [*]
```

---

## 6. Offline pipelines

Everything the runtime loads (graph, cases, GNN model) is produced by these
scripts. All of them reuse the runtime's own reasoning code.

```mermaid
flowchart TD
    DS[("Free-text dataset<br/>kinematics_final.json")] --> CONV["scripts.convert_question_dataset<br/>calcmate/question_import"]
    KG[("knowledge graph")] --> CONV
    EXT["scripts.extend_graph_2d_rotational_calculus<br/>(idempotent)"] --> KG
    CONV -->|"keeps a case only if the solver<br/>reproduces the dataset's answer"| EXP[("dataset_export/<br/>cases_v2.jsonl + splits.json")]
    EXP --> REPLAY["scripts.replay_validate<br/>ProgramExecutor (VM)"]
    EXP --> EVS["scripts.build_eval_sets<br/>CV folds + clean / dropped-given / paraphrase queries"]
    APPC[("data/cases/<br/>app corpus")] --> EVS
    EVS --> TRAIN["scripts.train_case_gnn<br/>gnn/training + query_cache + baselines + metrics"]
    TRAIN --> MODEL[("case_gnn*.pt<br/>wl_case_graph*.json")]
    MODEL --> EVAL["scripts.evaluate_case_graph<br/>A retrieval, B novel recipes, C end-to-end"]
    MODEL --> RUNTIME["GnnCaseRetriever<br/>(CALCMATE_RETRIEVAL_BACKEND=gnn)"]
```

The GNN itself (`calcmate/gnn/`):

```mermaid
flowchart LR
    Q["question"] --> WL["WL histogram<br/>wl_graph + engines.structure"]
    Q --> SEM["sentence embedding<br/>MiniLM (frozen)"]
    WL --> FUS["FusionEncoder"]
    SEM --> FUS
    CASES["case bank<br/>same features"] --> GAT["2 x GATLayer over the<br/>WL kNN case graph"]
    FUS --> ATT["attention over<br/>neighbour cases"]
    GAT --> ATT
    ATT --> VOTE["vote on recipe parts<br/>constraints + equations"]
    VOTE --> COMP["RecipeComposer<br/>(deterministic, verified)"]
```

---

## 7. Where each SOLID principle shows up

| Principle | Where | What it buys |
|---|---|---|
| **Single responsibility** | one stage class per phase (`pipeline/stages/`); fallback split into `candidates` / `borrowing` / `composing`; `question_import` split into `text` / `assignment` / `stages` / `solving` / `case_builder` / `converter` / `splits`; GNN offline code split into `training` / `query_cache` / `baselines` / `metrics` | each file has one reason to change |
| **Open/closed** | new problem shape = new `SolvingEngine`; new physics restriction = new `EquationRule`; new constraint wording source = new `ConstraintSource`; new VM opcode = one handler in `ProgramExecutor.OPS`; new kind of dataset question = one route in `question_import.converter.ROUTES`; new retriever = new `CaseRetriever` | extend by adding a class / entry, not by editing `if` chains |
| **Liskov substitution** | every retriever is usable wherever a `CaseRetriever` is expected; the GNN one adds voting through the `VotingRetriever` sub-protocol, which the fallback stage detects (`is_voting`) instead of type-checking | swap backends with one env var |
| **Interface segregation** | small protocols: `Extractor.extract`, `CaseRetriever.retrieve`, `NarrationStrategy.narrate`, `AttemptLogger.record`, `EquationRule.allows`, `SolvingEngine` (3 methods) | tests inject tiny fakes (`FixtureExtractor`, `FakeVotingRetriever`) |
| **Dependency inversion** | `pipeline/factory.py` is the only place concrete classes are chosen; the reasoner, `wl_graph` and the dataset importer all depend on the `SolvingEngine` abstraction, not on calculus / multi-stage internals | one solving path for the app, the WL maps and the importer |
