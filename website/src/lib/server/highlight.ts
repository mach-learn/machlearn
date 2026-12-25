import { createHighlighter } from 'shiki';

const highlighter = createHighlighter({
	themes: ['github-light-high-contrast', 'github-dark-high-contrast'],
	langs: ['rust', 'python', 'shellscript']
});

export type Lang = 'rust' | 'python' | 'shellscript';

/** Highlights at build time, so no highlighter ships to the browser. */
export async function highlight(code: string, lang: Lang = 'rust') {
	const source = code.trim();
	const html = (await highlighter).codeToHtml(source, {
		lang,
		themes: { light: 'github-light-high-contrast', dark: 'github-dark-high-contrast' },
		defaultColor: 'light-dark()'
	});
	return { source, html };
}

export type Code = Awaited<ReturnType<typeof highlight>>;
