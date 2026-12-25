import firstModel from '#lib/snippets/first_model.rs?raw';
import missing from '#lib/snippets/missing.rs?raw';
import pipeline from '#lib/snippets/pipeline.rs?raw';
import python from '#lib/snippets/python.py?raw';
import { highlight } from '#lib/server/highlight.ts';

export const load = async () => ({
	install: await highlight('cargo add machlearn\ncargo add ndarray@0.17', 'shellscript'),
	firstModel: await highlight(firstModel),
	pipeline: await highlight(pipeline),
	missing: await highlight(missing),
	features: await highlight('cargo add machlearn --features csv,parallel', 'shellscript'),
	pythonBuild: await highlight(
		'git clone https://github.com/mach-learn/machlearn\ncd machlearn/python\npython3 -m venv .venv\nsource .venv/bin/activate\npip install maturin numpy\nmaturin develop --release',
		'shellscript'
	),
	python: await highlight(python, 'python')
});
