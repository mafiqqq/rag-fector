// GherkinRagController.cs
// ======================
// ASP.NET Core 8 Web API — Gherkin RAG generation endpoint
//
// NuGet packages required:
//   Npgsql
//   Pgvector
//   OpenAI  (official OpenAI .NET SDK — works with OpenRouter via custom base URL)
//   Microsoft.AspNetCore.OpenApi
//
// Endpoint: POST /api/gherkin/generate
// Endpoint: GET  /api/gherkin/modules   (list available modules)

using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Mvc;
using Npgsql;
using Pgvector;
using OpenAI;
using OpenAI.Embeddings;
using OpenAI.Chat;

namespace GherkinRag.Controllers;

// ---------------------------------------------------------------------------
// Request / Response Models
// ---------------------------------------------------------------------------

public record GenerateRequest(
    string Prompt,           // "Create modeling object for product and factory"
    string FeatureName,      // User-supplied feature file name
    string FeatureNumber,    // User-supplied FF number e.g. "FF-042"
    string? Module,          // Optional: filter by domain module
    List<string>? Tags,      // Optional: e.g. ["@smoke"]
    int ScenarioCount = 3    // How many scenarios to generate
);

public record GenerateResponse(
    string FeatureFileContent,    // The raw Gherkin output — user copies this
    List<string> SourceScenarios, // Scenario titles that were retrieved as reference
    string? Warning
);

public record ModuleListResponse(List<string> Modules);

// ---------------------------------------------------------------------------
// Controller
// ---------------------------------------------------------------------------

[ApiController]
[Route("api/gherkin")]
public class GherkinRagController : ControllerBase
{
    private readonly IConfiguration _config;
    private readonly ILogger<GherkinRagController> _logger;

    private string ConnectionString => _config.GetConnectionString("Default")
        ?? throw new InvalidOperationException("Missing connection string 'Default'");

    // OpenRouter credentials & model names (from appsettings.json)
    private string OpenRouterKey     => _config["OpenRouter:ApiKey"]
        ?? throw new InvalidOperationException("Missing OpenRouter:ApiKey");

    private string OpenRouterBaseUrl => _config["OpenRouter:BaseUrl"]
        ?? "https://openrouter.ai/api/v1";

    private string EmbeddingModel => _config["OpenRouter:EmbeddingModel"] ?? "openai/text-embedding-3-small";
    private string ChatModel      => _config["OpenRouter:ChatModel"]      ?? "openai/gpt-4o-mini";

    public GherkinRagController(IConfiguration config, ILogger<GherkinRagController> logger)
    {
        _config = config;
        _logger = logger;
    }

    // -----------------------------------------------------------------------
    // POST /api/gherkin/generate
    // -----------------------------------------------------------------------
    [HttpPost("generate")]
    public async Task<ActionResult<GenerateResponse>> Generate(
        [FromBody] GenerateRequest request,
        CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(request.Prompt))
            return BadRequest("Prompt is required.");
        if (string.IsNullOrWhiteSpace(request.FeatureName))
            return BadRequest("FeatureName is required.");
        if (string.IsNullOrWhiteSpace(request.FeatureNumber))
            return BadRequest("FeatureNumber is required.");

        // 1. Embed the user's prompt via OpenRouter (OpenAI-compatible endpoint)
        //    The official OpenAI SDK accepts a custom endpoint via OpenAIClientOptions.
        var clientOptions = new OpenAIClientOptions
        {
            Endpoint = new Uri(OpenRouterBaseUrl)
        };
        var openai          = new OpenAIClient(new System.ClientModel.ApiKeyCredential(OpenRouterKey), clientOptions);
        var embeddingClient = openai.GetEmbeddingClient(EmbeddingModel);
        var embeddingResult = await embeddingClient.GenerateEmbeddingAsync(request.Prompt, cancellationToken: ct);
        var promptVector    = embeddingResult.Value.ToFloats().ToArray();

        // 2. Extract entity keywords from prompt (simple token filter)
        var entityKeywords = ExtractKeywords(request.Prompt);

        // 3. Retrieve relevant scenario chunks from pgvector
        var chunks = await RetrieveChunks(
            promptVector,
            entityKeywords,
            request.Module,
            request.Tags,
            topK: 8);

        if (chunks.Count == 0)
        {
            return Ok(new GenerateResponse(
                FeatureFileContent: GenerateFallbackSkeleton(request),
                SourceScenarios: [],
                Warning: "No closely matching scenarios found in the knowledge base. Generated a structural skeleton only."
            ));
        }

        // 4. Build generation prompt with retrieved examples as few-shot context
        var systemPrompt = BuildSystemPrompt();
        var userPrompt   = BuildUserPrompt(request, chunks);

        // 5. Call LLM for generation
        var chatClient = openai.GetChatClient(ChatModel);
        var messages = new List<ChatMessage>
        {
            new SystemChatMessage(systemPrompt),
            new UserChatMessage(userPrompt),
        };

        var completion = await chatClient.CompleteChatAsync(messages, cancellationToken: ct);
        var rawOutput  = completion.Value.Content[0].Text;

        // 6. Strip markdown fences if present
        var featureContent = StripMarkdownFences(rawOutput);

        // 7. Replace placeholder FF name/number with user-supplied values
        featureContent = InjectFeatureHeader(featureContent, request.FeatureName, request.FeatureNumber);

        var sourceScenarios = chunks.Select(c => c.ScenarioTitle).ToList();

        return Ok(new GenerateResponse(
            FeatureFileContent: featureContent,
            SourceScenarios: sourceScenarios,
            Warning: null
        ));
    }

    // -----------------------------------------------------------------------
    // GET /api/gherkin/modules
    // -----------------------------------------------------------------------
    [HttpGet("modules")]
    public async Task<ActionResult<ModuleListResponse>> GetModules()
    {
        await using var conn = new NpgsqlConnection(ConnectionString);
        await conn.OpenAsync();
        await using var cmd = new NpgsqlCommand(
            "SELECT DISTINCT module FROM ff_chunks WHERE module IS NOT NULL ORDER BY module", conn);
        await using var reader = await cmd.ExecuteReaderAsync();
        var modules = new List<string>();
        while (await reader.ReadAsync())
            modules.Add(reader.GetString(0));
        return Ok(new ModuleListResponse(modules));
    }

    // -----------------------------------------------------------------------
    // Private helpers
    // -----------------------------------------------------------------------

    private async Task<List<ChunkResult>> RetrieveChunks(
        float[]       queryVector,
        List<string>  entityKeywords,
        string?       module,
        List<string>? tags,
        int           topK)
    {
        await using var conn = new NpgsqlConnection(ConnectionString);
        conn.TypeMapper.UseVector();   // pgvector type mapping
        await conn.OpenAsync();

        var sb = new StringBuilder("""
            WITH base AS (
                SELECT scenario_title, feature_name, feature_file, tags,
                       entities, module, raw_steps, background_steps,
                       1 - (embedding <=> $1::vector) AS similarity
                FROM ff_chunks
                WHERE 1=1
            """);

        var parameters = new List<NpgsqlParameter>
        {
            new() { Value = new Vector(queryVector) }
        };
        int paramIdx = 2;

        if (entityKeywords.Count > 0)
        {
            sb.Append($" AND entities && ${paramIdx}::text[]");
            parameters.Add(new() { Value = entityKeywords.ToArray() });
            paramIdx++;
        }

        if (!string.IsNullOrEmpty(module))
        {
            sb.Append($" AND module = ${paramIdx}");
            parameters.Add(new() { Value = module });
            paramIdx++;
        }

        if (tags?.Count > 0)
        {
            sb.Append($" AND tags && ${paramIdx}::text[]");
            parameters.Add(new() { Value = tags.ToArray() });
            paramIdx++;
        }

        sb.Append($"""
            )
            SELECT * FROM base
            WHERE similarity > 0.30
            ORDER BY similarity DESC
            LIMIT ${paramIdx}
            """);
        parameters.Add(new() { Value = topK });

        await using var cmd = new NpgsqlCommand(sb.ToString(), conn);
        cmd.Parameters.AddRange(parameters.ToArray());

        var results = new List<ChunkResult>();
        await using var reader = await cmd.ExecuteReaderAsync();
        while (await reader.ReadAsync())
        {
            results.Add(new ChunkResult(
                ScenarioTitle:   reader.GetString(0),
                FeatureName:     reader.GetString(1),
                FeatureFile:     reader.GetString(2),
                Tags:            reader.GetFieldValue<string[]>(3).ToList(),
                Entities:        reader.GetFieldValue<string[]>(4).ToList(),
                Module:          reader.IsDBNull(5) ? null : reader.GetString(5),
                RawSteps:        JsonSerializer.Deserialize<List<StepDto>>(reader.GetString(6)) ?? [],
                BackgroundSteps: JsonSerializer.Deserialize<List<StepDto>>(reader.GetString(7)) ?? [],
                Similarity:      reader.GetDouble(8)
            ));
        }

        return results;
    }

    private static List<string> ExtractKeywords(string prompt)
    {
        // Simple lowercase word filter — extend with NLP/domain dictionary as needed
        var stopWords = new HashSet<string>
        {
            "a","an","the","for","and","or","in","on","of","to","with",
            "is","are","as","at","by","be","it","do","create","make","add",
            "test","scenario","feature","given","when","then","should","can",
            "write","generate","build"
        };

        return prompt.ToLower()
            .Split(' ', StringSplitOptions.RemoveEmptyEntries)
            .Select(w => new string(w.Where(char.IsLetter).ToArray()))
            .Where(w => w.Length > 2 && !stopWords.Contains(w))
            .Distinct()
            .ToList();
    }

    private static string BuildSystemPrompt() => """
        You are a senior QA engineer specialising in Behaviour-Driven Development (BDD).
        Your job is to write valid, professional Gherkin feature files.

        Rules you MUST follow:
        - Output ONLY valid Gherkin. No explanations, no markdown fences, no preamble.
        - Reuse existing step phrasings from the provided reference scenarios wherever possible.
          Do not invent new step phrasings when a suitable one exists.
        - Include a Background section if 2+ scenarios share the same Given steps.
        - Use Scenario Outline + Examples when testing multiple data variations.
        - Apply @smoke to happy-path scenarios, @regression to edge cases and negative tests.
        - Generate concise, meaningful scenario titles — not generic ones like "Test product creation".
        - Each scenario must cover a distinct behaviour; no duplicate coverage.
        - Steps must follow Given → When → Then → And ordering strictly.
        - The Feature header, number, and name will be injected separately — use the placeholder
          exactly: <<FEATURE_HEADER>>
        """;

    private static string BuildUserPrompt(GenerateRequest request, List<ChunkResult> chunks)
    {
        var sb = new StringBuilder();
        sb.AppendLine("== Reference scenarios (retrieved from your existing test suite) ==");
        sb.AppendLine();

        foreach (var chunk in chunks)
        {
            sb.AppendLine($"[Source: {chunk.FeatureFile} | Similarity: {chunk.Similarity:P0}]");
            if (chunk.BackgroundSteps.Count > 0)
            {
                sb.AppendLine("Background:");
                foreach (var s in chunk.BackgroundSteps)
                    sb.AppendLine($"  {s.Keyword} {s.Text}");
            }
            sb.AppendLine($"Scenario: {chunk.ScenarioTitle}");
            foreach (var s in chunk.RawSteps)
                sb.AppendLine($"  {s.Keyword} {s.Text}");
            sb.AppendLine();
        }

        sb.AppendLine("== Your task ==");
        sb.AppendLine($"User request: \"{request.Prompt}\"");
        sb.AppendLine($"Generate {request.ScenarioCount} scenarios.");
        sb.AppendLine();
        sb.AppendLine("Begin the output with <<FEATURE_HEADER>> on the first line, then write the scenarios.");

        if (request.Tags?.Count > 0)
            sb.AppendLine($"Apply these additional tags to all scenarios: {string.Join(" ", request.Tags)}");

        return sb.ToString();
    }

    private static string InjectFeatureHeader(string content, string featureName, string featureNumber)
    {
        var header = $"# {featureNumber}\nFeature: {featureName}";
        return content.Replace("<<FEATURE_HEADER>>", header);
    }

    private static string StripMarkdownFences(string text)
    {
        var lines = text.Split('\n').ToList();
        if (lines.Count > 0 && lines[0].TrimStart().StartsWith("```"))
            lines.RemoveAt(0);
        if (lines.Count > 0 && lines[^1].TrimStart().StartsWith("```"))
            lines.RemoveAt(lines.Count - 1);
        return string.Join('\n', lines).Trim();
    }

    private static string GenerateFallbackSkeleton(GenerateRequest request) =>
        $"""
        # {request.FeatureNumber}
        Feature: {request.FeatureName}

          # TODO: No matching reference scenarios found. Fill in steps manually.

          @smoke
          Scenario: [Describe happy path here]
            Given [precondition]
            When [action]
            Then [expected outcome]

          @regression
          Scenario: [Describe edge case here]
            Given [precondition]
            When [action]
            Then [expected outcome]
        """;
}

// ---------------------------------------------------------------------------
// Supporting DTOs
// ---------------------------------------------------------------------------

public record ChunkResult(
    string       ScenarioTitle,
    string       FeatureName,
    string       FeatureFile,
    List<string> Tags,
    List<string> Entities,
    string?      Module,
    List<StepDto> RawSteps,
    List<StepDto> BackgroundSteps,
    double       Similarity
);

public record StepDto(string Keyword, string Text);
