<script lang="ts">
	import { resolve } from '$app/paths';
	import CodeBlock from '#lib/components/CodeBlock.svelte';
	import { DOCS_RS, REPO } from '#lib/site.ts';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();

	const sections = [
		['install', 'Install'],
		['first-model', 'Fit a model'],
		['pipelines', 'Pipelines'],
		['validation', 'Cross-validation'],
		['missing-values', 'Missing values'],
		['features', 'Optional features'],
		['python', 'Python']
	];
</script>

<svelte:head>
	<title>Guide · MachLearn</title>
	<meta
		name="description"
		content="Install MachLearn, fit a first model, build pipelines, cross-validate, handle missing values and use it from Python."
	/>
</svelte:head>

<div class="wrap layout">
	<nav aria-label="On this page">
		<ul>
			{#each sections as [id, title] (id)}
				<li><a href="#{id}">{title}</a></li>
			{/each}
		</ul>
	</nav>

	<article>
		<h1>Guide</h1>

		<section id="install">
			<h2>Install</h2>
			<p>
				You need Rust 1.85 or newer. Add <code>ndarray</code> alongside MachLearn, because datasets and
				predictions are <code>ndarray</code> arrays.
			</p>
			<CodeBlock code={data.install} label="Terminal" />
		</section>

		<section id="first-model">
			<h2>Fit a model</h2>
			<p>
				Put your records and targets in a <code>Dataset</code>, split it, fit on one part and score on
				the other. Setting a seed makes the split repeatable.
			</p>
			<CodeBlock code={data.firstModel} label="src/main.rs" />
			<p>
				Other estimators follow the same steps. Options are set with <code>with_*</code> methods, and
				the ones that can be invalid return a <code>Result</code>.
			</p>
		</section>

		<section id="pipelines">
			<h2>Pipelines</h2>
			<p>
				A scaler fitted on all your data leaks information from the test set. A pipeline fits every step
				on the training data only, then applies the same steps when you predict.
			</p>
			<CodeBlock code={data.pipeline} label="Scale, then fit" />
		</section>

		<section id="validation">
			<h2>Cross-validation</h2>
			<p>
				One split can be lucky. Cross-validation fits a new model on each fold and gives you one score
				per fold.
			</p>
			<CodeBlock code={data.validation} label="Score a model on five folds" />
			<p>Choose the splitter that matches your data:</p>
			<div class="scroll-x">
				<table>
					<thead><tr><th>Splitter</th><th>Use it when</th></tr></thead>
					<tbody>
						<tr><td><code>KFold</code></td><td>Rows are independent of each other</td></tr>
						<tr><td><code>StratifiedKFold</code></td><td>Every fold should keep the class proportions</td></tr>
						<tr><td><code>GroupKFold</code></td><td>Several rows belong to the same person or device</td></tr>
						<tr><td><code>TimeSeriesSplit</code></td><td>Rows are in time order, and you predict the future</td></tr>
					</tbody>
				</table>
			</div>
			<p>
				The same folds work with <a href={resolve('/examples/[name]', { name: 'grid_search' })}>grid
				search</a>, randomized search and learning curves. To compare classifiers by ROC AUC or log
				loss, <a href={resolve('/examples/[name]', { name: 'probability_scoring' })}>score their
				probabilities</a>.
			</p>
			<p class="muted">
				<code>GroupKFold</code>, <code>TimeSeriesSplit</code> and probability scoring were added after
				Rust 0.2.0 and Python 0.3.0. Until the next releases, use them from the repository.
			</p>
		</section>

		<section id="missing-values">
			<h2>Missing values</h2>
			<p>
				<code>NaN</code> is the only marker for a missing value. Datasets, scalers and models reject
				it, so fill the gaps in the raw array first. Infinity is invalid everywhere.
			</p>
			<CodeBlock code={data.missing} label="Fill gaps with the column mean" />
			<p>
				You can also fill with the median or a constant. Arrow nulls are loaded as <code>NaN</code>, so
				the same step covers them.
			</p>
		</section>

		<section id="features">
			<h2>Optional features</h2>
			<p>Nothing here is on by default. Turn on what you need:</p>
			<CodeBlock code={data.features} label="Terminal" />
			<div class="scroll-x">
				<table>
					<thead><tr><th>Feature</th><th>Adds</th></tr></thead>
					<tbody>
						<tr><td><code>csv</code></td><td>Load a <code>Dataset</code> from a CSV file or reader</td></tr>
						<tr><td><code>arrow</code></td><td>Load arrays from an Arrow <code>RecordBatch</code></td></tr>
						<tr><td><code>serde</code></td><td>Serialize fitted models, with a version tag</td></tr>
						<tr><td><code>bincode</code></td><td>Save models in a compact binary format</td></tr>
						<tr><td><code>parallel</code></td><td>Use several cores for random forest training, cross-validation and search</td></tr>
					</tbody>
				</table>
			</div>
		</section>

		<section id="python">
			<h2>Python</h2>
			<p>
				The package is <code>machlearn-rs</code> on PyPI, and you import it as
				<code>mach_learn</code>. It needs Python 3.9 or newer.
			</p>
			<CodeBlock code={data.pythonInstall} label="Terminal" />
			<p>
				Regressors are fitted on a <code>Dataset</code>. Classifiers take the records and integer
				labels directly.
			</p>
			<CodeBlock code={data.python} label="Python" />
			<p>
				Cross-validation, searches and curves work with any model that has <code>fit</code> and
				<code>predict</code>, including your own classes:
			</p>
			<CodeBlock code={data.pythonTune} label="Tune a pipeline" />
			<p>
				The <a href={resolve('/python')}>Python API reference</a> lists every class and function. To
				build the package from source, see
				<a href="{REPO}/blob/main/python/README.md">its README</a>.
			</p>
		</section>

		<p>
			Next, browse the <a href={resolve('/examples')}>examples</a> or read the
			<a href={DOCS_RS}>Rust API docs</a>.
		</p>
	</article>
</div>

<style>
	.layout {
		display: grid;
		gap: 2rem 4rem;
		padding-top: clamp(1.5rem, 4vw, 3.5rem);
	}

	article {
		display: grid;
		grid-template-columns: minmax(0, 46rem);
		gap: 3.5rem;
	}

	section {
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		gap: 1rem;
	}

	nav ul {
		display: flex;
		flex-wrap: wrap;
		gap: 0.25rem 1.25rem;
		margin: 0;
		padding: 0;
		list-style: none;
	}

	nav a {
		display: block;
		padding-block: 0.25rem;
		color: var(--ink-2);
		text-decoration: none;
	}

	nav a:hover {
		color: var(--ink);
		text-decoration: underline;
	}

	@media (min-width: 60rem) {
		.layout {
			grid-template-columns: 11rem minmax(0, 1fr);
		}

		nav ul {
			position: sticky;
			top: 1.5rem;
			flex-direction: column;
		}
	}
</style>
