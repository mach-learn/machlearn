import { error } from '@sveltejs/kit';
import { examples, source } from '#lib/server/examples.ts';
import { highlight } from '#lib/server/highlight.ts';
import type { EntryGenerator, PageServerLoad } from './$types';

export const entries: EntryGenerator = () => examples.map(({ name }) => ({ name }));

export const load: PageServerLoad = async ({ params }) => {
	const example = examples.find(({ name }) => name === params.name);
	if (!example) error(404, 'Example not found');
	return {
		example,
		related: examples.filter(({ group, name }) => group === example.group && name !== example.name),
		code: await highlight(source(example.name)),
		command: await highlight(example.command, 'shellscript')
	};
};
