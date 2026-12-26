<script lang="ts">
	import { resolve } from '$app/paths';
	import CodeBlock from '#lib/components/CodeBlock.svelte';
	import IrisRuns from '#lib/components/IrisRuns.svelte';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();

	/** Each entry links to the example that shows it: [label, example name]. */
	const crates: { name: string; purpose: string; items: [string, string][] }[] = [
		{
			name: 'machlearn-linear',
			purpose: 'Regression and linear classification',
			items: [
				['Least squares', 'linear_regression'],
				['Ridge', 'ridge_regression'],
				['Lasso', 'lasso_regression'],
				['Elastic net', 'elastic_net_regression'],
				['Logistic regression', 'logistic_regression'],
				['Multiclass logistic', 'multiclass_logistic_regression'],
				['Linear discriminant analysis', 'linear_discriminant_analysis']
			]
		},
		{
			name: 'machlearn-trees',
			purpose: 'Trees and ensembles',
			items: [
				['Decision tree classifier', 'decision_tree_classifier'],
				['Decision tree regressor', 'decision_tree_regressor'],
				['Random forest classifier', 'random_forest_classifier'],
				['Random forest regressor', 'random_forest_regressor'],
				['Gradient boosting classifier', 'gradient_boosting_classifier'],
				['Multiclass gradient boosting', 'multiclass_gradient_boosting_classifier'],
				['Gradient boosting regressor', 'gradient_boosting_regressor'],
				['Histogram boosting classifier', 'hist_gradient_boosting_classifier'],
				['Histogram boosting regressor', 'hist_gradient_boosting_regressor'],
				['AdaBoost', 'adaboost_classifier']
			]
		},
		{
			name: 'machlearn-unsupervised',
			purpose: 'Neighbors, naive Bayes, clustering, decomposition',
			items: [
				['KNN classifier', 'knn_classifier'],
				['KNN regressor', 'knn_regressor'],
				['Gaussian NB', 'gaussian_naive_bayes'],
				['Multinomial NB', 'multinomial_naive_bayes'],
				['Bernoulli NB', 'bernoulli_naive_bayes'],
				['k-means', 'kmeans'],
				['DBSCAN', 'dbscan'],
				['Gaussian mixture', 'gaussian_mixture'],
				['PCA', 'pca']
			]
		},
		{
			name: 'machlearn-preprocessing',
			purpose: 'Preparing and loading data',
			items: [
				['Standard scaler', 'standard_scaler'],
				['Min-max scaler', 'min_max_scaler'],
				['Label encoder', 'label_encoder'],
				['One-hot encoder', 'one_hot_encoder'],
				['Polynomial features', 'polynomial_features'],
				['Imputer', 'simple_imputer'],
				['Variance threshold', 'variance_threshold'],
				['Select k best', 'select_k_best'],
				['Pipelines', 'pipeline_with_estimator'],
				['CSV', 'csv_dataset'],
				['Arrow', 'arrow_dataset']
			]
		},
		{
			name: 'machlearn-model-selection',
			purpose: 'Validation and tuning',
			items: [
				['Train/test split', 'train_test_split'],
				['K-fold', 'k_fold'],
				['Stratified k-fold', 'stratified_k_fold'],
				['Group and time-series splits', 'group_and_time_splits'],
				['Cross-validation', 'cross_validation'],
				['Scoring by probabilities', 'probability_scoring'],
				['Grid search', 'grid_search'],
				['Randomized search', 'randomized_search'],
				['Learning curve', 'learning_curve'],
				['Validation curve', 'validation_curve'],
				['Permutation importance', 'permutation_importance']
			]
		},
		{
			name: 'machlearn-metrics',
			purpose: 'Scoring',
			items: [
				['Regression', 'regression_metrics'],
				['Classification', 'classification_metrics'],
				['Binary probability', 'probability_metrics'],
				['Multiclass probability', 'multiclass_probability_metrics'],
				['Sample weights', 'sample_weights']
			]
		},
		{
			name: 'machlearn-core',
			purpose: 'Shared types and traits',
			items: [
				['Dataset', 'dataset'],
				['Fit and Predict for your own model', 'custom_model'],
				['Versioned model envelope', 'model_envelope']
			]
		}
	];
</script>

<svelte:head>
	<title>MachLearn: classical machine learning for Rust</title>
	<meta
		name="description"
		content="A CPU-first Rust library for classical machine learning on dense tabular data, with seeded, repeatable results."
	/>
</svelte:head>

<section class="wrap hero">
	<div class="pitch">
		<h1>Classical machine learning for Rust, repeatable from the seed up</h1>
		<p class="lead">
			MachLearn fits regressions, trees, clusters and more on dense tabular data, on the CPU. Give it
			the same data and the same seed, and you get the same model.
		</p>
		<p class="install"><code>cargo add machlearn</code></p>
		<p class="next">
			<a href={resolve('/guide')}>Fit your first model</a>
			<a href={resolve('/examples')}>Browse {data.exampleCount} examples</a>
		</p>
	</div>
	<IrisRuns />
</section>

<section class="wrap split">
	<div class="prose">
		<h2>That chart is this code</h2>
		<p>
			Each seed holds out 45 of Fisher’s 150 iris flowers, trains 100 trees on the rest, and predicts
			the species it hasn’t seen. MachLearn computed all ten runs when this site was made. Run seed 0
			yourself and you’ll get the same three mistakes.
		</p>
		<p>
			Every estimator works this way: configure it, call <code>fit</code>, then use the fitted value
			it returns. An unfitted model has no <code>predict</code>, so the compiler catches that mistake
			for you.
		</p>
		<p><a href={resolve('/examples/[name]', { name: 'iris_classification' })}>See the full program</a></p>
	</div>
	<CodeBlock code={data.iris} label="Random forest on Iris" />
</section>

<section class="wrap index">
	<h2>What’s in the workspace</h2>
	<p class="muted">
		One <code>machlearn</code> crate re-exports seven smaller ones. Every item links to a program you
		can run.
	</p>
	<dl>
		{#each crates as crate (crate.name)}
			<div>
				<dt>
					{crate.purpose}
					<code>{crate.name}</code>
				</dt>
				<dd>
					<ul>
						{#each crate.items as [label, name] (name)}
							<li><a href={resolve('/examples/[name]', { name })}>{label}</a></li>
						{/each}
					</ul>
				</dd>
			</div>
		{/each}
	</dl>
</section>

<section class="wrap notes">
	<div>
		<h2>Bad data stops at the door</h2>
		<p>
			A <code>Dataset</code> rejects empty, mismatched and non-finite input when you build it, and
			reports the problem as an error you can match on. Missing values are never filled in silently:
			you choose an imputer first.
		</p>
		<p><a href="{resolve('/guide')}#missing-values">How missing values work</a></p>
	</div>
	<div>
		<h2>Also from Python</h2>
		<p>
			The same estimators, transformers, metrics and model selection work on NumPy arrays. Install
			them with <code>pip install machlearn-rs</code>; you don’t need Rust.
		</p>
		<p>
			<a href="{resolve('/guide')}#python">Use it from Python</a> or read the
			<a href={resolve('/python')}>Python API reference</a>.
		</p>
	</div>
</section>

<style>
	section + section {
		margin-top: clamp(4rem, 9vw, 7.5rem);
	}

	.hero {
		display: grid;
		gap: 3rem clamp(2rem, 5vw, 5rem);
		padding-top: clamp(1.5rem, 4vw, 3.5rem);
	}

	.pitch {
		display: grid;
		gap: 1.5rem;
		align-content: start;
	}

	.lead {
		font-size: 1.2rem;
		line-height: 1.5;
		color: var(--ink-2);
	}

	.install code {
		display: inline-block;
		padding: 0.6rem 1rem;
		border-radius: 6px;
		background: var(--ink);
		color: var(--surface);
		font-size: 1rem;
		user-select: all;
	}

	.next {
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem 1.5rem;
		font-weight: 600;
	}

	.split {
		display: grid;
		gap: 2rem clamp(2rem, 5vw, 5rem);
		align-items: start;
	}

	.prose,
	.notes > div {
		display: grid;
		gap: 1rem;
		align-content: start;
	}

	@media (min-width: 60rem) {
		.hero {
			grid-template-columns: 5fr 6fr;
		}

		.split {
			grid-template-columns: 4fr 6fr;
		}
	}

	.index h2 {
		margin-bottom: 0.75rem;
	}

	dl {
		margin: 2rem 0 0;
	}

	dl > div {
		display: grid;
		gap: 0.5rem 2rem;
		padding-block: 1.1rem;
		border-top: 1px solid var(--line);
	}

	dt {
		font-weight: 600;
		line-height: 1.35;
	}

	dt code {
		display: block;
		margin-top: 0.2rem;
		color: var(--ink-2);
		font-size: 0.85rem;
		font-weight: 400;
	}

	dd {
		margin: 0;
	}

	dd ul {
		display: flex;
		flex-wrap: wrap;
		gap: 0.35rem 1.5rem;
		margin: 0;
		padding: 0;
		list-style: none;
	}

	.notes {
		display: grid;
		gap: 3rem clamp(2rem, 5vw, 5rem);
	}

	@media (min-width: 48rem) {
		dl > div {
			grid-template-columns: 18rem 1fr;
		}

		.notes {
			grid-template-columns: 1fr 1fr;
		}
	}
</style>
