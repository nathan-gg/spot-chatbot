"""
********************************************************************************

THIS FILE IS FOR EVALUATING THE CHATBOTS PERFORMANCE AND GETTING METRICS, THIS IS NOT THE INTERACTIVE CHATBOT

TRY THE DEPLOYED CHATBOT HERE: https://huggingface.co/spaces/ngeb25/SpotChatbot

********************************************************************************

Evaluation Version of Spot: The Spotify Chatbot
By Nathan Gebreab (301582871) & EmXi Vo (301600699)

Links to Model (Authentication from Meta Required): 
https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct
https://www.llama.com/llama-downloads/

Link to Dataset (created by Joakim Arvidsson):
https://www.kaggle.com/datasets/joebeachcapital/30000-spotify-songs

********************************************************************************

Method for Evaluation:
- Load the Spotify Dataset
- Create a set of test queries with expected parameters for each song by filtering through the entire dataset and only retrieving the songs that fit the expected criteria (ex. only songs with genre: "rock" if the query is "Give me 5 rock songs")
- For each of the 10 songs that the model retrieves, check to see if it fits the criteria for the expected parameters
    - If the song does fit the expected parameters it is labeled as a "relevant song"
- Because the expected criteria could fit any amount of songs but only 10 are being retrieved, recall is not important, only precision
- The precision score represents the percentage of songs retrieved that are in the expected criteria
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings('ignore')


print("Loading Spotify dataset...")
spotify_df = pd.read_csv('spotify_songs.csv')
spotify_df = spotify_df.drop_duplicates(subset=["track_name", "track_artist", "track_album_release_date"])

embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

def create_test_queries():
    test_queries = [
        {
            "query": "Give me 5 rock songs",
            "genre": "rock"
        },
        {
            "query": "I want to listen to something sad",
            "expected_criteria": {"tempo": (60, 100)},
        },
        {
            "query": "i want to listen to some high energy songs while i am working out!",
            "expected_criteria": {"energy": (0.6, 1.0)},
        },
        {
            "query": "music to dance to at my dance recital",
            "expected_criteria": {"danceability": (0.6, 1.0)},
        },
        {
            "query": "I want to listen to 4 taylor swift songs",
            "artist": "Taylor Swift",
        },
        {
            "query": "I want 8 neo soul songs",
            "subgenre": "neo soul",
        },
        {
            "query": "songs that start with Tree",
            "track_prefix": "Tree",
        },
        {
            "query": "Whats 1+1",
            "track_word": "two",
        },
        {
            "query": "I have depression",
            "expected_criteria": {"tempo": (60, 100), "energy": (0.1, 0.5)},
        },
        {
            "query": "give me popular Japanese songs",
            "expected_criteria": {"track_popularity": (75, 100)},
        }
    ]
    return test_queries

def get_answer_key(test_query, spotify_df):
    filtered_df = spotify_df.copy()
    
    """This section is to filter through the entire dataset to create an answer key for each query with a filtered version of the dataset"""

    if "artist" in test_query: # only songs with a specific artist
        filtered_df = filtered_df[
            filtered_df['track_artist'].str.contains(test_query['artist'], case=False, na=False)
        ]
    elif "track_word" in test_query: # only songs that contain a specfic word
        filtered_df = filtered_df[
            filtered_df['track_name'].str.contains(test_query['track_word'], na=False)
        ]
    elif "track_prefix" in test_query: # only songs that START with a specfic word
        filtered_df = filtered_df[
            filtered_df['track_name'].str.startswith(test_query['track_prefix'], na=False)
        ]
    elif test_query.get("genre"): # only songs with a specific genre
        filtered_df = filtered_df[
            filtered_df['playlist_genre'].str.lower() == test_query['genre'].lower()
        ]
    elif test_query.get("subgenre"): # only songs with a specific subgenre
        filtered_df = filtered_df[
            filtered_df['playlist_subgenre'].str.lower() == test_query['subgenre'].lower()
        ]
    
    # only songs that have the expected parameter value between the specificed min and max values
    for feature, (min_val, max_val) in test_query.get("expected_criteria", {}).items():
        if feature in filtered_df.columns:
            filtered_df = filtered_df[
                (filtered_df[feature] >= min_val) & (filtered_df[feature] <= max_val)
            ]
    
    # return the the amount of matching songs found based on the length of the filtered dataset
    print(f"{len(filtered_df)} songs match the expected parameters")
    return filtered_df

def retrieve_songs(query, spotify_df, embedding_model, top_k=10):

    """This is the retrieval function from main.py to get the songs from the dataset based on similarity from the user query"""

    documents = spotify_df.apply(
        lambda row: f"""Song: {row['track_name']},
        Album: {row['track_album_name']},
        Album Release Date: {row['track_album_release_date']},
        Artist: {row['track_artist']}, 
        Popularity: {row['track_popularity']},
        Playlist Genre: {row['playlist_genre']},
        Playlist Subgenre: {row['playlist_subgenre']},
        Danceability: {row['danceability']},
        Energy: {row['energy']},
        Key: {row['key']},
        Loudness: {row['loudness']},
        Mode: {row['mode']},
        Speechiness: {row['speechiness']},
        Acousticness: {row['acousticness']},
        Instrumentalness: {row['instrumentalness']},
        Liveness: {row['liveness']},
        Valence: {row['valence']},
        Tempo: {row['tempo']},
        Duration: {row['duration_ms']}
        """, 
        axis=1
    ).tolist()
    
    embeddings = embedding_model.encode(documents, show_progress_bar=False)
    query_embedding = embedding_model.encode([query])[0]

    similarities = np.array(list(map(lambda x: np.dot(query_embedding, x) / (np.linalg.norm(query_embedding) * np.linalg.norm(x)),
    embeddings
    )))
    
    result_df = spotify_df.copy()
    result_df['Similarity'] = similarities
    
    top_results = result_df.sort_values(by='Similarity', ascending=False).head(top_k)

    return top_results.drop('Similarity', axis=1), top_results['Similarity'].values


def calculate_recall(retrieved_songs, answer_key_songs):
    """Calculate recall: what fraction of relevant songs were retrieved?"""
    
    retrieved_tracks = set(
        zip(retrieved_songs['track_name'].values, 
            retrieved_songs['track_artist'].values,
            retrieved_songs['track_album_release_date'].values)
    )
    
    answer_key_tracks = set(
        zip(answer_key_songs['track_name'].values, 
            answer_key_songs['track_artist'].values,
            answer_key_songs['track_album_release_date'].values)
    )

    if len(answer_key_tracks) == 0:
        return 0.0
    
    intersection = retrieved_tracks.intersection(answer_key_tracks)
    recall = len(intersection) / len(answer_key_tracks)
    return recall


def calculate_precision(retrieved_songs, answer_key_songs):
    """Calculate precision: what fraction of retrieved songs are relevant?"""
    
    retrieved_tracks = set(
        zip(retrieved_songs['track_name'].values, 
            retrieved_songs['track_artist'].values,
            retrieved_songs['track_album_release_date'].values)
    )
    
    answer_key_tracks = set(
        zip(answer_key_songs['track_name'].values, 
            answer_key_songs['track_artist'].values,
            answer_key_songs['track_album_release_date'].values)
    )
    
    if len(retrieved_tracks) == 0:
        return 0.0
    
    intersection = retrieved_tracks.intersection(answer_key_tracks)
    precision = len(intersection) / len(retrieved_tracks)
    return precision


def calculate_f1_score(precision, recall):
    """Calculate F1 score (harmonic mean of precision and recall)"""
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def evaluate(test_queries, spotify_df, embedding_model, top_k=10):
    """Run evaluation on all test queries with improved metrics"""
    results = []
    
    for i, test_query in enumerate(test_queries):
        print(f"\nTesting query {i+1}/{len(test_queries)}: '{test_query['query']}'")
        
        answer_key = get_answer_key(test_query, spotify_df)
        
        retrieved, similarities = retrieve_songs(
            test_query['query'], spotify_df, embedding_model, top_k
        )
        
        recall = calculate_recall(retrieved, answer_key)
        precision = calculate_precision(retrieved, answer_key)
        f1 = calculate_f1_score(precision, recall)

        retrieved_tracks = set(
            zip(retrieved['track_name'].values,
                retrieved['track_artist'].values,
                retrieved['track_album_release_date'].values)
        )

        answer_key_tracks = set(
            zip(answer_key['track_name'].values,
                answer_key['track_artist'].values,
                answer_key['track_album_release_date'].values)
        )

        matches = len(retrieved_tracks.intersection(answer_key_tracks))
        
        print(f"   - {matches}/{len(retrieved)} retrieved songs are in answer key")
        print(f"   - Precision: {precision:.1%}")
        
        results.append({
            "Query": test_query['query'],
            "Answer Key Size": len(answer_key),
            "Retrieved": len(retrieved),
            "Matches": matches,
            "Recall": recall,
            "Precision": precision,
            "F1 Score": f1,
            "Avg Similarity": similarities.mean()
        })
    
    return pd.DataFrame(results)



def plot_results(results_df):
    """Create visualizations of the results"""
    
    # Set style
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 2. Answer Key Size Distribution
    axes[0].bar(range(len(results_df)), results_df['Answer Key Size'], color='skyblue')
    axes[0].set_title('Number of Relevant Songs per Query', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Query Index')
    axes[0].set_ylabel('Count')
    axes[0].set_xticklabels(range(len(results_df)), rotation=0)
    for i, v in enumerate(results_df['Answer Key Size']):
        axes[0].text(i, v + 20, str(v), ha='center', fontweight='bold')
    
    # 3. Average Metrics Comparison
    metrics = ['Recall', 'Precision', 'F1 Score']
    avg_metrics = results_df[metrics].mean()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    axes[1].bar(range(len(avg_metrics)), avg_metrics.values, color=colors)
    axes[1].set_title('Average Metrics', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Average Score')
    axes[1].set_ylim(0, 1)
    axes[1].set_xticks(range(len(avg_metrics)))
    axes[1].set_xticklabels(avg_metrics.index, rotation=45, ha='right')
    for i, v in enumerate(avg_metrics.values):
        axes[1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    # 6. Query-specific Criteria Precision
    results_df['Query_Short'] = results_df['Query'].str[:30] + '...'
    results_df.plot(x='Query_Short', y='Precision', kind='barh', 
                    ax=axes[2], legend=False, color='teal')
    axes[2].set_title('Precision by Query', fontsize=14, fontweight='bold')
    axes[2].set_xlabel('Precision')
    axes[2].set_ylabel('')
    axes[2].set_xlim(0, 1)
    
    plt.tight_layout()
    plt.savefig('spot_evaluation_visuals.png', dpi=300, bbox_inches='tight')
    print("\n✓ Visualization saved as 'spot_evaluation_visuals.png'")
    plt.show()

def main():
    print("=" * 60)
    print("\nEvaluation Version of Spot: The Spotify Chatbot\nBy Nathan Gebreab (301582871) & EmXi Vo (301600699)\n")
    print("=" * 60)
    
    # Create test queries
    test_queries = create_test_queries()
    print(f"\nCreated {len(test_queries)} test queries")
    
    # Run evaluation
    print("\nRunning evaluation...")
    results_df = evaluate(test_queries, spotify_df, embedding_model, top_k=10)
    
    # Display results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(results_df.to_string(index=False))
    
    # Summary statistics
    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)
    summary = results_df[['Recall', 'Precision', 'F1 Score',]].describe()
    print(summary)
    
    # Key insights
    print("\n" + "=" * 60)
    print("KEY INSIGHTS")
    print("=" * 60)
    print(f"Average Precision: {results_df['Precision'].mean():.1%}")
    print(f"\nTotal relevant songs across all queries: {results_df['Answer Key Size'].sum()}")
    print(f"Average relevant songs per query: {results_df['Answer Key Size'].mean():.0f}")
    
    # save the results to the directory
    results_df.to_csv('spot_evaluation_data.csv', index=False)
    print("\n✓ Results saved to 'spot_evaluation_data.csv'")
    
    # create visualizations using results_df
    print("\nGenerating visualizations...")
    plot_results(results_df)
    
    print("\n" + "=" * 60)
    print("Evaluation of Spot is Complete!")
    print("=" * 60)

# if __name__ == "__main__":
main()