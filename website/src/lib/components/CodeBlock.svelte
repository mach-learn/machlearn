<script lang="ts">
	import type { Code } from '#lib/server/highlight.ts';

	let { code, label }: { code: Code; label: string } = $props();
	let status = $state('Copy');
	let timer: ReturnType<typeof setTimeout>;

	async function copy() {
		try {
			await navigator.clipboard.writeText(code.source);
			status = 'Copied';
		} catch {
			status = 'Copy failed';
		}
		clearTimeout(timer);
		timer = setTimeout(() => (status = 'Copy'), 2000);
	}
</script>

<figure>
	<figcaption>
		<span>{label}</span>
		<button type="button" onclick={copy} aria-live="polite">{status}</button>
	</figcaption>
	<!-- Generated at build time from files in this repository. -->
	{@html code.html}
</figure>

<style>
	figure {
		margin: 0;
		min-width: 0;
		background: var(--sunken);
		border-radius: 6px;
	}

	figcaption {
		display: flex;
		justify-content: space-between;
		align-items: center;
		gap: 1rem;
		padding: 0.35rem 0.5rem 0 1.1rem;
		font-size: 0.875rem;
		color: var(--ink-2);
	}

	button {
		min-height: 2rem;
		padding: 0 0.6rem;
		border: 0;
		border-radius: 4px;
		background: none;
		color: inherit;
		font: inherit;
		cursor: pointer;
	}

	button:hover {
		background: var(--line);
		color: var(--ink);
	}

	figure :global(pre) {
		margin: 0;
		padding: 0.5rem 1.1rem 1.1rem;
		overflow-x: auto;
		background: none !important;
		font: 400 0.875rem/1.65 var(--mono);
		tab-size: 4;
	}

	figure :global(pre code) {
		font-size: inherit;
	}
</style>
