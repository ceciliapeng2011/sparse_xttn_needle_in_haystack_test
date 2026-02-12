import random
# import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import time
import argparse
import openvino_genai as ov_genai
import sys
import os
import openvino as ov

def _print_openvino_info_box():
    try:
        ov_path = getattr(ov, "__file__", "<unknown>")
        ov_ver = getattr(ov, "__version__", "<unknown>")
    except Exception:
        ov_path, ov_ver = "<unknown>", "<unknown>"

    try:
        core = ov.Core()
        gpu_name = core.get_property("GPU", "FULL_DEVICE_NAME")
    except Exception as e:
        gpu_name = f"(error: {e})"

    plugins_path = os.environ.get("OV_PLUGINS_PATH", "(not set)")

    lines = [
        f"PID: {os.getpid()}",
        f"OpenVINO: {ov_path}  {ov_ver}",
        f"GPU: {gpu_name}",
        f"OV_PLUGINS_PATH: {plugins_path}",
    ]

    try:
        import shutil
        term_width = shutil.get_terminal_size((80, 20)).columns
    except Exception:
        term_width = 80

    content_width = max(len(l) for l in lines) + 4
    box_width = min(max(content_width, 60), term_width - 2)

    CYAN = "\033[1;36m"
    YELLOW = "\033[1;33m"
    RESET = "\033[0m"

    border = CYAN + "=" * box_width + RESET
    print("\n" + border)
    for l in lines:
        inner = l.ljust(box_width - 4)
        print(CYAN + "| " + RESET + YELLOW + inner + RESET + CYAN + " |" + RESET)
    print(border + "\n")

_print_openvino_info_box()



def generate_long_distractor_text(target_length):
    """Generate long distractor text using templates and variations"""
    
    # Template categories with variations
    templates = {
        'business': [
            "The quarterly earnings report shows {metric} performance with {trend} growth in the {sector} sector.",
            "Market analysts predict {trend} conditions for {sector} companies in the upcoming fiscal year.",
            "The merger between {company1} and {company2} is expected to create significant {impact} in the industry.",
            "Investment portfolios focusing on {sector} assets have shown {performance} returns this quarter.",
            "Corporate restructuring at {company1} has led to {change} in their operational efficiency metrics."
        ],
        'technology': [
            "The latest {tech_type} technology demonstrates {improvement} in processing capabilities and energy efficiency.",
            "Software developers are implementing {framework} solutions to address {challenge} in modern applications.",
            "Cloud computing infrastructure has evolved to support {scale} operations with {reliability} uptime guarantees.",
            "Machine learning algorithms are being optimized for {application} with {accuracy} performance metrics.",
            "Cybersecurity protocols now include {security_measure} to protect against {threat_type} vulnerabilities."
        ],
        'science': [
            "Recent research in {field} has revealed {discovery} that could impact {application} significantly.",
            "The experimental results show {correlation} between {variable1} and {variable2} in controlled conditions.",
            "Scientists have developed a new {method} for analyzing {subject} with {precision} accuracy rates.",
            "Clinical trials demonstrate {effectiveness} of the treatment protocol across {population} demographics.",
            "Environmental studies indicate {trend} patterns in {ecosystem} over the past {timeframe} period."
        ],
        'education': [
            "Educational institutions are adopting {approach} methodologies to improve {outcome} in student performance.",
            "The curriculum redesign focuses on {skill} development through {method} learning experiences.",
            "Assessment strategies now incorporate {technique} to measure {competency} more effectively.",
            "Faculty development programs emphasize {area} training to enhance {quality} in instruction delivery.",
            "Student engagement metrics show {improvement} when using {tool} in classroom environments."
        ],
        'healthcare': [
            "Medical professionals report {outcome} results when implementing {procedure} in patient care protocols.",
            "Healthcare systems are integrating {technology} to streamline {process} and reduce operational costs.",
            "Patient satisfaction surveys indicate {rating} approval for {service} delivery improvements.",
            "Pharmaceutical research has identified {compound} as effective for treating {condition} symptoms.",
            "Diagnostic accuracy has improved by {percentage} with the introduction of {equipment} technology."
        ]
    }
    
    # Replacement variables
    replacements = {
        'metric': ['strong', 'moderate', 'exceptional', 'steady', 'robust'],
        'trend': ['positive', 'negative', 'stable', 'volatile', 'improving'],
        'sector': ['technology', 'healthcare', 'finance', 'manufacturing', 'retail'],
        'company1': ['TechCorp', 'InnovateLtd', 'GlobalSys', 'NextGen Inc', 'FutureTech'],
        'company2': ['DataFlow', 'SmartSolutions', 'ProActive', 'Synergy Corp', 'Optimal Systems'],
        'impact': ['synergies', 'cost savings', 'market expansion', 'innovation', 'efficiency gains'],
        'performance': ['outstanding', 'satisfactory', 'below-average', 'exceptional', 'consistent'],
        'change': ['improvements', 'reductions', 'increases', 'optimizations', 'enhancements'],
        'tech_type': ['quantum computing', 'artificial intelligence', 'blockchain', 'IoT', 'edge computing'],
        'improvement': ['significant advances', 'breakthrough progress', 'incremental gains', 'major improvements'],
        'framework': ['microservices', 'containerized', 'serverless', 'distributed', 'cloud-native'],
        'challenge': ['scalability issues', 'security concerns', 'performance bottlenecks', 'integration problems'],
        'scale': ['enterprise-level', 'global-scale', 'high-volume', 'mission-critical', 'large-scale'],
        'reliability': ['99.9%', '99.99%', '99.5%', '99.95%', 'high-availability'],
        'application': ['image recognition', 'natural language processing', 'predictive analytics', 'recommendation systems'],
        'accuracy': ['improved', 'enhanced', 'optimized', 'superior', 'advanced'],
        'security_measure': ['multi-factor authentication', 'encryption protocols', 'intrusion detection', 'access controls'],
        'threat_type': ['malware', 'phishing', 'ransomware', 'data breach', 'social engineering'],
        'field': ['neuroscience', 'genetics', 'materials science', 'climate research', 'biotechnology'],
        'discovery': ['new findings', 'breakthrough results', 'significant correlations', 'novel mechanisms'],
        'variable1': ['temperature', 'pressure', 'concentration', 'frequency', 'duration'],
        'variable2': ['reaction rate', 'efficiency', 'stability', 'output', 'performance'],
        'method': ['analytical technique', 'measurement protocol', 'testing procedure', 'evaluation framework'],
        'subject': ['molecular structures', 'cellular behavior', 'chemical reactions', 'biological processes'],
        'precision': ['high', 'exceptional', 'improved', 'enhanced', 'superior'],
        'effectiveness': ['promising', 'significant', 'moderate', 'substantial', 'encouraging'],
        'population': ['diverse', 'targeted', 'broad', 'specific', 'representative'],
        'ecosystem': ['forest ecosystems', 'marine environments', 'urban areas', 'agricultural regions'],
        'timeframe': ['five-year', 'decade-long', 'multi-year', 'extended', 'longitudinal'],
        'approach': ['innovative', 'evidence-based', 'student-centered', 'technology-enhanced', 'collaborative'],
        'outcome': ['learning outcomes', 'academic achievement', 'skill development', 'knowledge retention'],
        'skill': ['critical thinking', 'problem-solving', 'communication', 'analytical', 'creative'],
        'method': ['interactive', 'experiential', 'project-based', 'inquiry-driven', 'hands-on'],
        'technique': ['formative assessment', 'peer evaluation', 'portfolio review', 'competency mapping'],
        'competency': ['student progress', 'learning effectiveness', 'skill mastery', 'knowledge application'],
        'area': ['pedagogical', 'technological', 'assessment', 'curriculum', 'research'],
        'quality': ['teaching effectiveness', 'student engagement', 'learning outcomes', 'educational impact'],
        'tool': ['digital platforms', 'interactive software', 'collaborative tools', 'simulation programs'],
        'improvement': ['significant increases', 'notable improvements', 'measurable gains', 'positive changes'],
        'outcome': ['positive', 'encouraging', 'significant', 'measurable', 'substantial'],
        'procedure': ['treatment protocols', 'diagnostic procedures', 'therapeutic interventions', 'care pathways'],
        'technology': ['electronic health records', 'telemedicine platforms', 'AI diagnostics', 'wearable devices'],
        'process': ['patient intake', 'treatment delivery', 'care coordination', 'discharge planning'],
        'rating': ['high', 'excellent', 'positive', 'favorable', 'outstanding'],
        'service': ['patient care', 'treatment', 'diagnostic', 'therapeutic', 'support'],
        'compound': ['novel therapeutic agents', 'bioactive molecules', 'pharmaceutical compounds', 'drug candidates'],
        'condition': ['chronic', 'acute', 'inflammatory', 'degenerative', 'autoimmune'],
        'percentage': ['25%', '30%', '40%', '35%', '45%'],
        'equipment': ['advanced imaging', 'diagnostic', 'monitoring', 'therapeutic', 'analytical']
    }
    
    def fill_template(template):
        """Fill a template with random replacements"""
        result = template
        for key, values in replacements.items():
            if '{' + key + '}' in result:
                result = result.replace('{' + key + '}', random.choice(values))
        return result
    
    # Generate text
    text_parts = []
    current_length = 0
    
    while current_length < target_length:
        # Choose random category and template
        category = random.choice(list(templates.keys()))
        template = random.choice(templates[category])
        
        # Fill template
        sentence = fill_template(template)
        
        # Add some connecting phrases occasionally
        if random.random() < 0.3 and text_parts:
            connectors = [
                "Furthermore, ", "Additionally, ", "Moreover, ", "In contrast, ",
                "Similarly, ", "However, ", "Nevertheless, ", "Consequently, ",
                "On the other hand, ", "In addition, ", "Meanwhile, ", "Subsequently, "
            ]
            sentence = random.choice(connectors) + sentence.lower()
        
        text_parts.append(sentence)
        current_length += len(sentence.split())
        
        # Add paragraph breaks occasionally
        if random.random() < 0.2:
            text_parts.append("\n\n")
    
    return " ".join(text_parts)

def count_qwen_tokens(text, model_name="Qwen/Qwen3-8B"):
    """Count tokens for Qwen models"""
    start_time = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokens = tokenizer.encode(text, add_special_tokens=True)
    end_time = time.time()
    return len(tokens)

def create_reasoning_needle_test(hay_stack_text: str):
    """Needle requires reasoning, not just retrieval"""
    
    # Scatter related information throughout text
    clues = [
        "John was born in 1985",
        "The company was founded 25 years before John turned 30", 
        "The merger happened 5 years after the company was founded"
    ]
    
    # haystack_text = generate_long_distractor_text(context_length - 300)
    
    words = hay_stack_text.split()
    
    # Insert clues at different positions
    positions = [len(words)//5, 2*len(words)//3, 4*len(words)//5]
    
    for clue, pos in zip(clues, positions):
        words.insert(pos, clue + ".")
    
    full_text = " ".join(words)
    
    # Requires reasoning: 1985 + 30 - 25 = 1990, then 1990 + 5 = 1995
    question = "In what year did the merger happen?"
    answer = "1995"
    
    return full_text, question, answer

def run_needle_haystack_test(pipe: any, file_path: str ):
    """Run needle in haystack tests"""
    results = {}
    correct = 0
    total = 1  # Run 5 tests per length
    
    haystack_text = None
    with open(file_path, "r") as file:
        haystack_text = file.read()
    length = count_qwen_tokens(haystack_text)
    print(f'Number of tokens is {length}')

    for i in range(total):
        # Test different positions
        # position = ["beginning", "middle", "end"][i % 3]
        text, question, correct_answer = create_reasoning_needle_test(haystack_text)
        
        # Create prompt
        prompt = f"Text: {text}\n\nQuestion: {question}\nAnswer:"
        generation_config = ov_genai.GenerationConfig()
        response = pipe.generate(prompt, generation_config)
        
        # Check if correct answer is in response
        if correct_answer in response:
            correct += 1
        
        print(f"  Test {i+1} {'✓' if correct_answer in response else '✗'}")
        print(f"    Expected: {correct_answer}, Got: {response.strip()}")
    
    accuracy = correct / total
    results[length] = accuracy
    print(f"Context length {length}: {accuracy:.2%} accuracy")
    
    return results




def run_quick_validation(model_name_or_path: str, file_path: str, sparse_attn: bool, threshold: float):
    """Run all quick validation tests"""
    
    print(f"Loading model: {model_name_or_path}")
    
    scheduler_config = ov_genai.SchedulerConfig()
    scheduler_config.enable_prefix_caching = True
    scheduler_config.max_num_batched_tokens = sys.maxsize
    if sparse_attn is True:
        scheduler_config.use_sparse_attention = True
        scheduler_config.sparse_attention_config.mode = ov_genai.SparseAttentionMode.XATTENTION
        scheduler_config.sparse_attention_config.xattention_threshold = threshold
        # pipe = ov_genai.LLMPipeline(model_name_or_path,"GPU", scheduler_config=scheduler_config,config={"KEY_CACHE_QUANT_MODE": "BY_TOKEN"})
        pipe = ov_genai.LLMPipeline(
            model_name_or_path,
            "GPU",
            scheduler_config=scheduler_config,
            KEY_CACHE_QUANT_MODE="BY_TOKEN"
        )
    else:
        pipe = ov_genai.LLMPipeline(model_name_or_path,"GPU", scheduler_config=scheduler_config)
    
    print("="*50)
    print("QUICK VALIDATION TESTS")
    print("="*50)
    
    # Run tests
    start_time = time.time()
    
    # Test 1: Needle in Haystack
    print("\nNEEDLE IN HAYSTACK TEST")
    needle_results = run_needle_haystack_test(pipe, file_path)
    
    total_time = time.time() - start_time
    
    # Summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"Total time: {total_time:.1f} seconds")
    print(f"Needle in Haystack: {needle_results}")
    
    return {
        "needle_haystack": needle_results,
        "total_time": total_time
    }

# Usage
if __name__ == "__main__":
    # Test your model
    parser = argparse.ArgumentParser(description='Large Context OOM Failure')
    parser.add_argument('--model_path', help='Model Path')
    parser.add_argument('--file_path', help='Enter the file path')
    parser.add_argument(
    '--sparse_attn',
    action='store_true',  # Sets to True if flag is present, False otherwise
    required=False,
    help='Enable sparse attention'
    )
    parser.add_argument(
    '--threshold',
    type=float,
    required=False,
    default=0.9,
    help='Sparse Atten Threshold'
    )
    
    args = parser.parse_args()
    print(f"🤖 Model Path: {args.model_path}")
    print(f"🤖 File Path: {args.file_path}")
    print(f"🤖 Enable Sparse Attention: {args.sparse_attn}")
    print(f"🤖 Attention Threshold: {args.threshold}")
    results = run_quick_validation(args.model_path, args.file_path, args.sparse_attn, args.threshold)