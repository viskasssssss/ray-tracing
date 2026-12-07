RWTexture2D<float4> outputTexture;
RWTexture2D<float4> accumulationTexture;

uniform float4x4 inverseProjection;
uniform float4x4 inverseView;
uniform float3 rayOrigin;
uniform uint seed;
uniform uint frameIndex;

struct Ray {
    float3 origin;
    float3 direction;
};

struct Material
{
    float3 albedo;
    float roughness;
    float3 emissionColor;
    float emissionPower;
    float metallic;
    float transmission;
    float ior;
    float _pad; // Total = 48 bytes
};

float3 getEmission(Material material) {
    return material.emissionColor * material.emissionPower;
}

struct Sphere
{
    float3 position;
    float radius;
    uint materialIndex;
    uint3 _pad;
};

struct Scene
{
    StructuredBuffer<Sphere> spheres;
    StructuredBuffer<Material> materials;
    uint sphereCount;
    uint materialCount;
};

struct HitPayload {
    float HitDistance;
    float3 WorldPosition;
    float3 WorldNormal;

    int ObjectIndex;
    bool FrontFace;
}

struct RenderSettings
{
    uint maxBounces;
    uint accumulate; // 0 = false, 1 = true
    float2 _pad;     // Pads to 16 bytes
    float3 skyColor;
    float _pad2;
};

uniform RenderSettings settings;
ParameterBlock<Scene> scene;

float3 ACESFilm(float3 x)
{
    float a = 2.51f;
    float b = 0.03f;
    float c = 2.43f;
    float d = 0.59f;
    float e = 0.14f;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float3 SRGBToLinear(float3 srgb)
{
    return pow(max(srgb, 0.0f), 2.2f);
}

float3 getSkyColor() {
    return settings.skyColor;
}

float nextFloat(inout uint state)
{
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    word = (word >> 22u) ^ word;
    return float(word) / 4294967295.0;
}

float3 randomFloat3(inout uint state, float3 minVal, float3 maxVal)
{
    float3 r = float3(nextFloat(state), nextFloat(state), nextFloat(state));
    return lerp(minVal, maxVal, r);
}

float3 randomInUnitSphere(inout uint state)
{
    // Rejection-free spherical sampling
    float z = nextFloat(state) * 2.0f - 1.0f;
    float a = nextFloat(state) * 6.2831853f;
    float r = sqrt(max(0.0f, 1.0f - z * z));
    return float3(r * cos(a), r * sin(a), z);
}

uint pcg(inout uint state)
{
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

uint initSeed(uint3 tid, uint frameSeed)
{
    uint s = tid.x * 1973u + tid.y * 9277u + frameSeed * 26699u | 1u;
    pcg(s);
    pcg(s);
    return s;
}


HitPayload closestHit(Ray ray, float hitDistance, int objectIndex) {
    Sphere closestSphere = scene.spheres[objectIndex];

    HitPayload payload;
    payload.HitDistance = hitDistance;
    payload.ObjectIndex = objectIndex;
    payload.WorldPosition = ray.origin + hitDistance * ray.direction;

    float3 outwardNormal = normalize(payload.WorldPosition - closestSphere.position);
    payload.FrontFace = dot(ray.direction, outwardNormal) < 0.0;
    payload.WorldNormal = payload.FrontFace ? outwardNormal : -outwardNormal;

    return payload;
}

HitPayload miss(Ray ray) {
    HitPayload payload;
    payload.HitDistance = -1.0;
    return payload;
}


HitPayload traceRay(Ray ray) {
    if (scene.sphereCount == 0) {
        return miss(ray);
    }

    int closestSphere = -1;
    float hitDistance = 1e30;

    for (int i = 0; i < scene.sphereCount; ++i) {
        Sphere sphere = scene.spheres[i];
        float3 origin = ray.origin - sphere.position;
        float radius = sphere.radius;

        // (bx^2 + by^2)t^2 + (2(axbx + ayby))t + (ax^2 + ay^2 - r^2) = 0
        // a = ray origin
        // b = ray direction
        // r = radius
        // t = hit distance

        float a = dot(ray.direction, ray.direction);
        float b = 2.0 * dot(origin, ray.direction);
        float c = dot(origin, origin) - radius * radius;

        // Quadratic formula discriminant:
        // b^2 - 4ac

        float discriminant = b * b - 4.0 * a * c;
        
        if (discriminant < 0.0)
            continue;

        // (-b +- sqrt(discriminant)) / 2a
        float sqrtD = sqrt(discriminant);
        float t = (-b - sqrtD) / (2.0f * a);
        if (t < 0.0001f)
        {
            // Ray origin is inside the sphere; test exit intersection
            t = (-b + sqrtD) / (2.0f * a);
        }

        if (t > 0.0001f && t < hitDistance)
        {
            hitDistance = t;
            closestSphere = int(i);
        }
    }

    if (closestSphere < 0)
        return miss(ray);

    return closestHit(ray, hitDistance, closestSphere);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    uint width, height;
    outputTexture.GetDimensions(width, height);

    if (tid.x >= width || tid.y >= height)
        return;

    uint rngState = initSeed(tid, seed);

    float2 uv = (float2(tid.xy) + 0.5) / float2(width, height);
    uv.y = 1.0 - uv.y;
    uv = uv * 2.0 - 1.0;

    float4 target = mul(inverseProjection, float4(uv.x, uv.y, 1.0f, 1.0f));
    float3 rayDirection = mul(inverseView, float4(normalize(target.xyz / target.w), 0.0f)).xyz;
    Ray ray;
    ray.origin = rayOrigin;
    ray.direction = rayDirection;

    float3 light = float3(0.0);
    float3 contribution = float3(1.0);

    for (int i = 0; i < settings.maxBounces; i++) {
        HitPayload payload = traceRay(ray);
        if (payload.HitDistance < 0.0) {
            light += getSkyColor() * contribution;
            break;
        }

        Sphere sphere = scene.spheres[payload.ObjectIndex];
        Material material = scene.materials[sphere.materialIndex];

        light += getEmission(material) * contribution;

        float3 N = payload.WorldNormal;
        float3 unitDir = normalize(ray.direction);
        float3 V = -normalize(ray.direction);
        float alpha = material.roughness * material.roughness;

        if (nextFloat(rngState) < material.transmission)
        {
            // Ratio of indices of refraction (air = 1.0)
            float eta = payload.FrontFace ? (1.0f / material.ior) : material.ior;

            float cosTheta = saturate(dot(V, N));
            float sinTheta = sqrt(max(0.0f, 1.0f - cosTheta * cosTheta));

            // Total Internal Reflection check
            bool cannotRefract = (eta * sinTheta) > 1.0f;

            // Schlick Fresnel reflectance for dielectric interface
            float r0 = (material.ior - 1.0) / (material.ior + 1.0);
            r0 *= r0;

            float fresnel = r0 + (1.0 - r0) * pow(1.0 - cosTheta, 5.0);

            float3 jitter = randomInUnitSphere(rngState) * alpha;

            if (cannotRefract || fresnel > nextFloat(rngState))
            {
                // Reflect off glass surface (or total internal reflection)
                ray.origin = payload.WorldPosition + N * 0.0001f;
                ray.direction = normalize(reflect(unitDir, N) + jitter);
            }
            else
            {
                // Refract through glass surface (Snell's law)
                ray.origin = payload.WorldPosition - N * 0.0001f;
                ray.direction = normalize(refract(unitDir, N, eta) + jitter);
                // Tint transmitted light
                contribution *= SRGBToLinear(material.albedo);
            }
            continue;
        }

        // Schlick Fresnel: dielectrics have F0 = 0.04, metals use albedo as F0
        float3 F0 = lerp(float3(0.04), material.albedo, material.metallic);
        float cosTheta = max(dot(N, V), 0.0);
        float3 F = F0 + (1.0 - F0) * pow(1.0 - cosTheta, 5.0);

        // Probability of a specular reflection bounce vs. diffuse bounce
        float specChance = lerp(max(F.r, max(F.g, F.b)), 1.0, material.metallic);
        bool isSpecular = nextFloat(rngState) < specChance;

        ray.origin = payload.WorldPosition + N * 0.0001;

        if (isSpecular)
        {
            float3 pureReflect = reflect(unitDir, N);
            float3 diffuseDir = normalize(N + randomInUnitSphere(rngState));
            ray.direction = normalize(lerp(pureReflect, diffuseDir, alpha));
            contribution *= F / max(specChance, 0.001);
        }
        else
        {
            ray.direction = normalize(N + randomInUnitSphere(rngState));
            contribution *= SRGBToLinear(material.albedo) * (1.0 - F) / max(1.0 - specChance, 0.001);
        }
    }



    float3 color = light;

    if (settings.accumulate != 0)
    {
        if (frameIndex == 1)
            accumulationTexture[tid.xy] = float4(color, 1.0);
        else
            accumulationTexture[tid.xy] += float4(color, 1.0);

        float3 accumulated =
            accumulationTexture[tid.xy].rgb / float(frameIndex);

        outputTexture[tid.xy] = float4(ACESFilm(accumulated), 1.0);
    }
    else
    {
        outputTexture[tid.xy] = float4(ACESFilm(color), 1.0);
    }
}
