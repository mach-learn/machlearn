import { readFileSync, readdirSync } from 'node:fs';
import { resolve } from 'node:path';

// The library's own examples are the single source of truth for these pages.
// Vite always runs from website/, one level below the repository root.
const directory = resolve(process.cwd(), '../examples');

export interface Example {
	name: string;
	summary: string;
	command: string;
	group: string;
}

/** Display order, with the pattern that assigns an example to each group. */
const groups: [title: string, pattern: RegExp][] = [
	['Real datasets', /^(iris_|mtcars_)/],
	['Parallel execution', /^parallel_/],
	['Saving and loading', /(serde|envelope|persistence|csv_dataset|arrow_dataset)/],
	['Trees and ensembles', /(tree|forest|boosting|adaboost)/],
	['Support vector machines', /support_vector/],
	['Linear models', /(linear|ridge|lasso|elastic|logistic)/],
	['Neighbors and naive Bayes', /(knn|bayes)/],
	['Clustering and decomposition', /(kmeans|dbscan|mixture|pca)/],
	['Metrics', /metrics$/],
	['Model selection', /(split|fold|cross_|scoring|grid|search|curve|importance)/],
	['Preprocessing', /(scaler|encoder|features|threshold|k_best|imputer|transformer|pipeline)/],
	['Core types', /./]
];

const groupOf = (name: string) => groups.find(([, pattern]) => pattern.test(name))![0];

export const source = (name: string) => readFileSync(resolve(directory, `${name}.rs`), 'utf8');

function load(): Example[] {
	const index = new Map<string, { summary: string; command: string }>();
	const row = /^\|\s*`(\w+)`\s*\|\s*(.*?)\s*\|\s*`(.*?)`\s*\|$/gm;
	for (const [, name, summary, command] of readFileSync(
		resolve(directory, 'README.md'),
		'utf8'
	).matchAll(row)) {
		// Drop the "(see the [project page](…))" note, which points back here.
		index.set(name, {
			summary: summary.replace(/\s*\(see the \[.*$/, '').replaceAll('`', ''),
			command
		});
	}

	return readdirSync(directory)
		.filter((file) => file.endsWith('.rs'))
		.map((file) => {
			const name = file.slice(0, -3);
			// Examples missing from the README index still get a page, described
			// by the first sentence of their module docs.
			const entry = index.get(name) ?? describe(name);
			return { name, group: groupOf(name), ...entry };
		});
}

function describe(name: string) {
	const code = source(name);
	const docs = [...code.matchAll(/^\/\/! ?(.*)$/gm)].map((match) => match[1]).join(' ');
	return {
		summary: docs.split(/\.\s|\.$/)[0],
		command: code.match(/cargo run --example [^"`]+/)?.[0].trim() ?? `cargo run --example ${name}`
	};
}

export const examples = load();

export const groupedExamples = groups
	.map(([title]) => ({ title, examples: examples.filter((example) => example.group === title) }))
	.filter((group) => group.examples.length > 0)
	// "Parallel execution" and persistence match first but read better last.
	.sort((a, b) => rank(a.title) - rank(b.title));

function rank(title: string) {
	const order = [
		'Real datasets',
		'Core types',
		'Preprocessing',
		'Linear models',
		'Support vector machines',
		'Trees and ensembles',
		'Neighbors and naive Bayes',
		'Clustering and decomposition',
		'Model selection',
		'Metrics',
		'Saving and loading',
		'Parallel execution'
	];
	return order.indexOf(title);
}
