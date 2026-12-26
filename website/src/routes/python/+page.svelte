<script lang="ts">
	import { resolve } from '$app/paths';
	import { REPO } from '#lib/site.ts';
	import type { Docs, Member } from '#lib/server/python-api.ts';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();
	let query = $state('');

	const groups = $derived.by(() => {
		const words = query.toLowerCase().split(/[\s_.]+/).filter(Boolean);
		return data.groups
			.map((group) => ({
				...group,
				entries: group.entries.filter((entry) => {
					const members = [...entry.methods, ...entry.attributes].map((member) => member.name);
					const text = [entry.name, group.title, ...entry.docs.flat(), ...members]
						.join(' ')
						.toLowerCase();
					return words.every((word) => text.includes(word));
				})
			}))
			.filter((group) => group.entries.length > 0);
	});
	const count = $derived(groups.reduce((total, group) => total + group.entries.length, 0));
</script>

<svelte:head>
	<title>Python API · MachLearn</title>
	<meta
		name="description"
		content="Reference for every class and function in mach_learn, the Python package for MachLearn."
	/>
</svelte:head>

{#snippet text(docs: Docs)}
	{#each docs as paragraph, index (index)}
		<p>
			{#each paragraph as part, position (position)}{#if position % 2}<code>{part}</code
					>{:else}{part}{/if}{/each}
		</p>
	{/each}
{/snippet}

{#snippet members(title: string, list: Member[])}
	{#if list.length}
		<h4>{title}</h4>
		<dl>
			{#each list as member (member.name)}
				<dt>
					{#each member.signatures as signature (signature)}<pre><code>{signature}</code></pre>{/each}
				</dt>
				<dd>{@render text(member.docs)}</dd>
			{/each}
		</dl>
	{/if}
{/snippet}

<div class="wrap layout">
	<nav aria-label="On this page">
		<ul>
			{#each groups as group (group.id)}
				<li><a href="#{group.id}">{group.title}</a></li>
			{/each}
		</ul>
	</nav>

	<article>
		<header>
			<h1>Python API</h1>
			<p>
				Install with <code>pip install machlearn-rs</code> and import <code>mach_learn</code>. New here?
				Start with <a href="{resolve('/guide')}#python">the guide</a>.
			</p>
			<p>
				Records are two-dimensional <code>float64</code> arrays with one row per sample. Results of
				training, such as <code>coefficients</code>, raise <code>RuntimeError</code> until you call
				<code>fit</code>.
			</p>
			<p class="muted">
				This page follows the main branch, which can be ahead of PyPI. The
				<a href="{REPO}/blob/main/python/CHANGELOG.md">changelog</a> says what each release added.
			</p>
			<div class="filter">
				<label for="filter">Filter the reference</label>
				<input id="filter" type="search" bind:value={query} autocomplete="off" />
				<span class="muted" role="status">{count} {count === 1 ? 'entry' : 'entries'}</span>
			</div>
		</header>

		{#each groups as group (group.id)}
			<section id={group.id}>
				<h2>{group.title}</h2>
				<ul class="index">
					{#each group.entries as entry (entry.name)}
						<li><a href="#{entry.name}">{entry.name}</a></li>
					{/each}
				</ul>
				{#each group.entries as entry (entry.name)}
					<div class="entry" id={entry.name}>
						<h3><a href="#{entry.name}">{entry.name}</a></h3>
						{#each entry.signatures as signature (signature)}
							<pre class="signature"><code>{signature}</code></pre>
						{/each}
						{@render text(entry.docs)}
						{@render members('Methods', entry.methods)}
						{@render members('Attributes', entry.attributes)}
					</div>
				{/each}
			</section>
		{:else}
			<p>Nothing matches “{query}”. Try a class or method name, such as “predict_proba”.</p>
		{/each}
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
		grid-template-columns: minmax(0, 50rem);
		gap: 4rem;
		align-content: start;
	}

	header,
	section,
	.entry {
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		gap: 1rem;
	}

	.entry {
		margin-top: 1rem;
		padding-top: 1.75rem;
		border-top: 1px solid var(--line);
		scroll-margin-top: 0;
	}

	ul {
		display: flex;
		flex-wrap: wrap;
		gap: 0.25rem 1.25rem;
		margin: 0;
		padding: 0;
		list-style: none;
	}

	.index {
		font-family: var(--mono);
		font-size: 0.875rem;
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

	h3 {
		font: 400 1.25rem/1.3 var(--mono);
		overflow-wrap: anywhere;
	}

	h3 a {
		text-decoration: none;
	}

	h3 a:hover {
		text-decoration: underline;
	}

	h4 {
		margin: 0.5rem 0 0;
		font-size: 1rem;
		font-weight: 600;
	}

	pre {
		margin: 0;
		white-space: pre-wrap;
		overflow-wrap: anywhere;
		font: 400 0.875rem/1.6 var(--mono);
	}

	pre code {
		font-size: inherit;
	}

	.signature {
		padding: 0.8rem 1.1rem;
		border-radius: 6px;
		background: var(--sunken);
	}

	dl {
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		margin: 0;
	}

	dd {
		display: grid;
		gap: 0.5rem;
		margin: 0.15rem 0 1rem;
		color: var(--ink-2);
	}

	.filter {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.5rem 1rem;
	}

	input {
		width: min(100%, 20rem);
		min-height: 2.75rem;
		padding: 0 0.8rem;
		border: 1px solid var(--ink-2);
		border-radius: 6px;
		background: var(--surface);
		color: inherit;
		font: inherit;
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
