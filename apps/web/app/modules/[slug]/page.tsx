import Link from "next/link";
import { notFound } from "next/navigation";
import { modules } from "@/lib/modules";
import { FraudForm } from "@/components/fraud-form";

type Props = { params: Promise<{ slug: string }> };

export const generateStaticParams = () => modules.map(({ slug }) => ({ slug }));

export async function generateMetadata({ params }: Props) {
  const { slug } = await params;
  return { title: modules.find(item => item.slug === slug)?.name ?? "Module" };
}

export default async function ModulePage({ params }: Props) {
  const { slug } = await params;
  const item = modules.find(module => module.slug === slug);
  if (!item) notFound();
  const Icon = item.icon;
  return (
    <>
      <div className="page-heading"><div><h1>{item.name}</h1><p>{item.description}</p></div><Link href="/modules" className="text-link">All modules</Link></div>
      {slug === "fraud-nlp" ? <FraudForm /> : <section className={`detail-card ${item.color}`}>
        <div className="flex items-center justify-between"><span className="module-icon"><Icon size={24} /></span><span className="planned">{item.status}</span></div>
        <h2>Module boundary</h2>
        <dl className="facts">
          <div><dt>Input</dt><dd>{item.input}</dd></div>
          <div><dt>Output</dt><dd>{item.output}</dd></div>
          <div><dt>Python package</dt><dd><code>sada.modules.{item.directory}</code></dd></div>
        </dl>
        <Link href="/audio" className="text-link">Open audio analysis</Link>
      </section>}
    </>
  );
}
