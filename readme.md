# Physics-Informed Symbolic Regression System

An evolutionary algorithm framework for discovering physics equations from data using semantic analysis and domain-specific pattern recognition.

## Overview

This system discovers physics equations by combining symbolic regression with physics priors. It identifies relationships like quantum harmonic oscillator ground states, electromagnetic wave relations, and relativistic energy-momentum equations from raw data.

## Technical Implementation

### Core Components

**EnhancedCausalProgram**: Program representation that compiles candidate equations, performs semantic analysis, and tracks variable usage. Uses Python AST to understand equation structure rather than treating expressions as strings.

**SemanticASTAnalyzer**: AST visitor that identifies physics patterns by analyzing function calls, binary operations, and variable dependencies. Detects patterns like:
- sin/cos calls → harmonic oscillations
- exp with negative args → exponential decay
- sqrt patterns → magnitude relations
- Addition of squares → relativistic forms

**CompositePhysicsTemplate**: Domain-specific equation templates including:
- Quantum blocks: Gaussian wavefunctions, harmonic oscillator forms
- EM blocks: Coulomb law, wave relations, field equations  
- Relativistic blocks: Energy-momentum relations, Lorentz factors

**AdvancedFitnessEvaluator**: Multi-objective fitness function balancing:
- Accuracy scoring with MSE-based metrics
- Physics bonuses for domain-appropriate patterns
- Simplicity penalties for unnecessary complexity
- Variable usage penalties for unused inputs

**AdvancedMultiScaleEvolver**: Main evolutionary loop with diversity maintenance, elite preservation, and structure-preserving genetic operators.

### Key Technical Features

**AST-Based Pattern Recognition**: Uses Python's ast module to parse equations and identify physics structures. The SemanticASTAnalyzer walks the syntax tree looking for specific patterns.

**Variable Usage Validation**: Critical component ensuring all provided variables are used meaningfully. The ImprovedVariableUsageAnalyzer tracks usage in computational contexts rather than parameter definitions.

**Domain-Specific Fitness**: Adapts evaluation based on physics domain:
- EM waves: Bonus for E/c relationships, penalty for 1/r² in wave context
- Static fields: Rewards inverse square laws, penalties for c constants
- Relativity: Preference for sqrt(a² + b²) with momentum/mass variables

**Template-Guided Search**: Uses physics templates instead of random generation for relativistic energy, quantum states, and electromagnetic relations.

### Evolutionary Operators

**Semantic Crossover**: AST-aware recombination that maintains equation simplicity. Prevents bloat by avoiding combination of simple expressions into complex ones. Strong preference for preserving single-term solutions when they have high fitness.

**Domain-Specific Mutation**: Targeted parameter mutations based on detected patterns:
- Wave parameters: Mutates frequency and phase coefficients
- Exponential parameters: Adjusts decay constants
- Magnitude parameters: Modifies coefficients inside sqrt expressions
- EM parameters: Preserves speed of light constants

**Bloat Prevention**: Multiple mechanisms prevent unnecessary complexity:
- Multi-term penalty for expressions with multiple additive terms
- Length-based penalties for overly complex code
- Simplicity bonuses for elegant single-function expressions
- Strong bias against combining simple parents into complex offspring

### Algorithm Flow

1. **Population Initialization**: Creates initial population using domain-specific templates (70%), general templates (20%), and random simple programs (10%)

2. **Fitness Evaluation**: Each program evaluated on accuracy, physics validity, simplicity, and variable usage

3. **Selection and Reproduction**: Tournament selection with diversity consideration creates offspring through semantic crossover and mutation

4. **Diversity Maintenance**: Fitness sharing prevents premature convergence to local optima

5. **Elite Preservation**: Best solutions maintained across generations

### Physics Domain Handling

**Quantum Mechanics**: 
- Templates focus on Gaussian forms: exp(-x²), exp(-x²/2σ²)
- Bonuses for wave function patterns
- Penalties for inappropriate oscillatory components

**Electromagnetism**:
- Context-aware evaluation distinguishing wave vs static field problems
- Wave context: Massive bonuses for E/c relations, penalties for 1/r²
- Static context: Rewards inverse square laws, penalties for c constants
- Automatic detection based on input variables (E,z,t vs r)

**Relativity**:
- Strong preference for sqrt structures with sum of squares
- Bonuses for energy-momentum relations with p,m,c variables
- Recognition of alternative forms like mc²√(1 + (p/mc)²)
- Penalties for linear combinations in relativistic context

### Usage Examples

The system discovers equations from data arrays:

Quantum harmonic oscillator ground state:
- Input: x positions, target: ψ₀(x) = exp(-αx²/2)
- Discovers: exp(-x²) forms with correct Gaussian structure

Electromagnetic wave relationship:
- Input: E field values and positions, target: B = E/c
- Discovers: E / 3e8 capturing the electromagnetic wave relation

Relativistic energy-momentum:
- Input: momentum, mass, speed of light arrays, target: E = √((mc²)² + (pc)²)
- Discovers: sqrt((m*c**2)**2 + (p*c)**2) and alternative forms

### Results and Validation

The system includes validation that checks discovered equations for:
- Correct mathematical structure (Gaussian exp(-x²), E/c ratios, relativistic sqrt forms)
- Appropriate physics patterns for the given domain
- Variable usage completeness
- Equation complexity warnings for overly complex solutions

### Installation and Dependencies

Requires:
- numpy: Numerical computations and array operations
- scipy: Special functions, signal processing, FFT analysis
- torch: Neural network components (if using hybrid approaches)
- ast: Built-in Python module for syntax tree analysis

### Performance Characteristics

- Population size: 50-100 individuals depending on problem complexity
- Generations: 30-150 for convergence
- Success rate: High for well-posed physics problems with clean data
- Scalability: Handles 1D problems well, extensible to higher dimensions

.cbrwx
