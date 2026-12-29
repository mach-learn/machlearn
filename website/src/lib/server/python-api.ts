import { readFileSync, readdirSync } from 'node:fs';
import { resolve } from 'node:path';

// Signatures come from the type stubs and descriptions from the bindings' doc
// comments, which are also the docstrings that `help()` shows in Python.
const stubs = readFileSync(
	resolve(process.cwd(), '../python/python/mach_learn/__init__.pyi'),
	'utf8'
);
const bindings = resolve(process.cwd(), '../python/src');

/** Text split into paragraphs, each alternating between prose and code. */
export type Docs = string[][];

export interface Member {
	name: string;
	/** One entry per overload. */
	signatures: string[];
	docs: Docs;
}

export interface Entry extends Member {
	kind: 'class' | 'function';
	methods: Member[];
	attributes: Member[];
}

/** Page order, with the binding files that belong to each group. */
const groups: [title: string, id: string, files: string[]][] = [
	['Data', 'data', ['dataset']],
	['Preprocessing', 'preprocessing', ['preprocessing', 'feature_selection', 'column_transformer', 'pipeline']],
	['Linear models', 'linear-models', ['linear']],
	['Support vector machines', 'svm', ['svm']],
	['Trees and ensembles', 'trees', ['trees', 'boosting', 'hist_boosting']],
	['Neighbors and naive Bayes', 'neighbors', ['neighbors', 'naive_bayes']],
	['Clustering and decomposition', 'clustering', ['cluster', 'decomposition']],
	['Model selection', 'model-selection', ['model_selection', 'evaluation']],
	['Metrics', 'metrics', ['metrics']]
];

interface Source {
	file: string;
	docs: string;
	members: Map<string, string>;
}

/** Collects the doc comments of every class, function and member. */
function readBindings() {
	const sources = new Map<string, Source>();
	for (const path of readdirSync(bindings).filter((path) => path.endsWith('.rs'))) {
		const file = path.slice(0, -3);
		const classes = new Map<string, Source>();
		let docs: string[] = [];
		let className: string | undefined;
		let isFunction = false;
		let current: Source | undefined;

		for (const line of readFileSync(resolve(bindings, path), 'utf8').split('\n')) {
			const doc = line.match(/^\s*\/\/\/ ?(.*)$/);
			if (doc) {
				docs.push(doc[1]);
				continue;
			}
			className = line.match(/^#\[pyclass\(name = "(\w+)"/)?.[1] ?? className;
			isFunction ||= line.startsWith('#[pyfunction');

			const text = docs.join('\n');
			const struct = line.match(/^pub struct (\w+)/);
			const block = line.match(/^impl (\w+)/);
			const topLevel = line.match(/^(?:pub )?fn (\w+)/);
			const member = line.match(/^ {4}(?:pub )?(?:fn (\w+)|(\w+): )/);
			if (struct) {
				current = undefined;
				if (className) {
					current = { file, docs: text, members: new Map() };
					sources.set(className, current);
					classes.set(struct[1], current);
				}
			} else if (block) {
				current = classes.get(block[1]);
			} else if (topLevel) {
				if (isFunction) sources.set(topLevel[1], { file, docs: text, members: new Map() });
				current = undefined;
			} else if (member) {
				if (text) current?.members.set(member[1] ?? member[2], text);
			} else if (/^\s*(#|$)/.test(line) || /^[\s)\]]/.test(line)) {
				// Attributes sit between a doc comment and its item.
				continue;
			}
			docs = [];
			className = undefined;
			isFunction = false;
		}
	}
	return sources;
}

const parse = (docs = ''): Docs =>
	docs
		.split(/\n\s*\n/)
		.filter(Boolean)
		.map((paragraph) => paragraph.replaceAll('\n', ' ').split('`'));

/** Splits at commas that are not inside brackets or quotes. */
function splitArguments(text: string) {
	const parts = [''];
	let depth = 0;
	let quoted = false;
	for (const char of text) {
		if (char === '"') quoted = !quoted;
		if (!quoted && '[('.includes(char)) depth++;
		if (!quoted && '])'.includes(char)) depth--;
		if (char === ',' && depth === 0 && !quoted) parts.push('');
		else parts[parts.length - 1] += char;
	}
	return parts.map((part) => part.trim()).filter(Boolean);
}

// Private names in the stubs, spelled out for readers.
const aliases = new Map(
	[...stubs.matchAll(/^(_\w+) = (.+)$/gm)].map(([, name, type]) => [name, type])
);
const readable = (type: string) =>
	type
		.replace(/\b_\w+\b/g, (name) => aliases.get(name) ?? name.slice(1))
		.replaceAll('np.', '')
		.replaceAll('NDArray', 'ndarray');

function signature(name: string, parameters: string, returns: string) {
	const parts = splitArguments(readable(parameters)).filter((part) => part !== 'self');
	const result = returns === 'None' ? '' : ` -> ${readable(returns)}`;
	const line = `${name}(${parts.join(', ')})${result}`;
	return line.length <= 76 ? line : `${name}(\n    ${parts.join(',\n    ')},\n)${result}`;
}

function readStubs() {
	const sources = readBindings();
	const entries = new Map<string, Entry & { file: string }>();
	const blocks = stubs.matchAll(/^(?:class (\w+)[^\n]*:\n((?:(?: {4}.*)?\n)+)|def (\w+)\(([^]*?)\) -> (.+): \.\.\.$)/gm);

	for (const [, className, body, functionName, parameters, returns] of blocks) {
		const name = className ?? functionName;
		if (name.startsWith('_')) continue;
		const source = sources.get(name);
		if (!source?.docs) throw new Error(`No doc comment found for mach_learn.${name}`);

		const existing = entries.get(name);
		if (existing) {
			existing.signatures.push(signature(name, parameters, returns));
			continue;
		}
		const entry: Entry & { file: string } = {
			name,
			file: source.file,
			kind: className ? 'class' : 'function',
			signatures: className ? [] : [signature(name, parameters, returns)],
			docs: parse(source.docs),
			methods: [],
			attributes: []
		};
		entries.set(name, entry);

		const members = (body ?? '').matchAll(
			/^((?: {4}@\w+\n)*) {4}def (\w+)\(([^]*?)\) -> (.+): \.\.\.$/gm
		);
		for (const [, decorators, member, memberParameters, memberReturns] of members) {
			if (member === '__init__') {
				entry.signatures.push(signature(name, memberParameters, 'None'));
				continue;
			}
			if (member.startsWith('__')) continue;
			const docs = parse(source.members.get(member));
			if (docs.length === 0) throw new Error(`No doc comment found for ${name}.${member}`);
			if (decorators.includes('@property')) {
				entry.attributes.push({
					name: member,
					signatures: [`${member}: ${readable(memberReturns)}`],
					docs
				});
			} else {
				const label = decorators.includes('@staticmethod') ? `${name}.${member}` : member;
				const text = signature(label, memberParameters, memberReturns);
				const previous = entry.methods.find((method) => method.name === member);
				if (previous) previous.signatures.push(text);
				else entry.methods.push({ name: member, signatures: [text], docs });
			}
		}
	}
	return [...entries.values()];
}

const entries = readStubs();

export const pythonApi = groups.map(([title, id, files]) => ({
	title,
	id,
	entries: entries
		.filter((entry) => files.includes(entry.file))
		.map(({ file: _, ...entry }): Entry => entry)
}));

const listed = pythonApi.reduce((total, group) => total + group.entries.length, 0);
if (listed !== entries.length) throw new Error('A binding file is missing from the Python API groups');
